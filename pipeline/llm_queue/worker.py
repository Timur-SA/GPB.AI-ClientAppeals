"""Обработчик очередей: генерация, проверка и суммаризация ответов.

python -m pipeline.llm_queue.worker generate — ответы FAQ/LLM и черновики L2
python -m pipeline.llm_queue.worker verify   — проверка и суммаризация ответов
"""

import asyncio
import logging
import os
import signal
import socket
import sys
import time
from typing import Any
from uuid import uuid4

from pipeline.l2.briefing import check_generated_draft
from pipeline.orchestrator.costs import capture_external_costs
from redis.asyncio import Redis
from redis.exceptions import RedisError, ResponseError

from .faq import check_answer, check_answer_decisions, generate_answer, summarize_answer
from .messages import FAQ_GENERATE, FAQ_VERIFY, L2_DRAFT, RESULTS, DraftJob, FaqJob, JobResult
from .models import ModelSettings

logger = logging.getLogger(__name__)

GROUP = "llm"
# FAQ раньше черновиков: там ответа ждёт клиент.
STREAMS = {"generate": (FAQ_GENERATE, L2_DRAFT), "verify": (FAQ_VERIFY,)}
TRIES = 3
BLOCK_MS = 1000
# Задание упавшего обработчика забирает другой. Дольше одно задание не длится.
ABANDONED_MS = 240_000


class Worker:
    def __init__(self, redis: Any, role: str, models: ModelSettings, *, pause: float = 1.0) -> None:
        self.redis = redis
        self.streams = STREAMS[role]
        self.models = models
        self.pause = pause

    async def run(self, stop: asyncio.Event, slots: int) -> None:
        async with asyncio.TaskGroup() as group:
            for slot in range(slots):
                group.create_task(self._serve(f"{socket.gethostname()}-{slot}", stop))

    async def _serve(self, name: str, stop: asyncio.Event) -> None:
        ready = False
        while not stop.is_set():
            try:
                if not ready:
                    await self._create_groups()
                    ready = True
                for stream, message_id, fields in await self._take(name):
                    await self._handle(stream, message_id, fields)
            except RedisError as error:
                # После перезапуска Redis группы нужно создать заново.
                ready = False
                logger.warning("Redis unavailable: %s", type(error).__name__)
                await asyncio.sleep(self.pause)

    async def _create_groups(self) -> None:
        for stream in self.streams:
            try:
                await self.redis.xgroup_create(stream, GROUP, "0", mkstream=True)
            except ResponseError as error:
                if "BUSYGROUP" not in str(error):
                    raise

    async def _take(self, name: str) -> list[tuple[str, str, dict[str, str]]]:
        for stream in self.streams:
            claimed = await self.redis.xautoclaim(stream, GROUP, name, ABANDONED_MS, count=1)
            if claimed[1]:
                return [(stream, *claimed[1][0])]
        # Сначала без ожидания и по порядку, чтобы FAQ обгонял черновики.
        for stream in self.streams:
            if reply := await self.redis.xreadgroup(GROUP, name, {stream: ">"}, count=1):
                return [(stream, *reply[0][1][0])]
        reply = await self.redis.xreadgroup(
            GROUP, name, dict.fromkeys(self.streams, ">"), count=1, block=BLOCK_MS
        )
        return [(stream, *message) for stream, messages in reply for message in messages]

    async def _handle(self, stream: str, message_id: str, fields: dict[str, str]) -> None:
        try:
            if stream == L2_DRAFT:
                target, message = await self._draft(DraftJob.model_validate_json(fields["job"]))
            else:
                job = FaqJob.model_validate_json(fields["job"])
                step = self._verify if stream == FAQ_VERIFY else self._generate
                target, message = await step(job)
        except KeyError, ValueError:
            logger.error("Broken job dropped: %s %s", stream, message_id)
            target, message = None, None
        # Следующий шаг и удаление задания выполняются вместе: оно не потеряется и не раздвоится.
        async with self.redis.pipeline(transaction=True) as pipe:
            if target is not None and message is not None:
                pipe.xadd(target, {"job": message.model_dump_json()})
            pipe.xack(stream, GROUP, message_id)
            pipe.xdel(stream, message_id)
            await pipe.execute()

    async def _generate(self, job: FaqJob) -> tuple[str, Any]:
        if job.mode == "faq" and job.faq_answer:
            answer = job.faq_answer
        else:
            generator = self.models.primary_generation
            answer = await self._ask(generate_answer, job, generator.complete)
        if answer is None:
            return RESULTS, JobResult(request_id=job.request_id, outcome="failed")
        return FAQ_VERIFY, job.model_copy(update={"draft": answer})

    async def _verify(self, job: FaqJob) -> tuple[str, Any]:
        decision = self.models.decision
        if getattr(decision, "uses_decisions_api", False):
            verdict = await self._ask(check_answer_decisions, job, decision.decide)
        else:
            verdict = await self._ask(check_answer, job, decision.complete)
        if verdict is None:
            return RESULTS, JobResult(request_id=job.request_id, outcome="failed")
        logger.info(
            "Answer check %s: mode=%s verdict=%s criteria=%s",
            job.request_id,
            job.mode,
            verdict.verdict,
            verdict.criteria_ok,
        )
        if verdict.verdict == "valid" and verdict.criteria_ok:
            return RESULTS, JobResult(request_id=job.request_id, outcome="ready", text=job.draft)
        if verdict.verdict == "summarize":
            summary = await self._ask(summarize_answer, job, self.models.summary.complete)
            if summary is None:
                return RESULTS, JobResult(request_id=job.request_id, outcome="failed")
            return RESULTS, JobResult(request_id=job.request_id, outcome="ready", text=summary)
        if job.mode == "faq" and not job.faq_tried:
            remark = verdict.remark or "Ответ не прошёл проверку."
            return FAQ_GENERATE, job.model_copy(
                update={
                    "mode": "llm",
                    "faq_tried": True,
                    "remark": remark,
                    "draft": "",
                }
            )
        return RESULTS, JobResult(request_id=job.request_id, outcome="rejected")

    async def _draft(self, job: DraftJob) -> tuple[str, Any]:
        def generate() -> str | None:
            if (
                job.expires_at is None
                or time.time() >= job.expires_at
                or job.context.reference is None
                or not job.context.regulation_excerpt
            ):
                return None
            return self.models.summary.generate(job.context)

        with capture_external_costs() as costs:
            text = await self._ask(generate)
        if not text:
            outcome = "failed"
        elif check_generated_draft(text, job.context):
            outcome = "ready"
        else:
            outcome = "rejected"
        return RESULTS, JobResult(
            request_id=job.request_id,
            outcome=outcome,
            text=text if outcome == "ready" else "",
            execution_id=uuid4(),
            usage=tuple(costs),
        )

    async def _ask(self, call: Any, *arguments: Any) -> Any:
        """Вызывает LLM в потоке, повторяет при сбое. None — все попытки неудачны."""
        for attempt in range(1, TRIES + 1):
            try:
                return await asyncio.to_thread(call, *arguments)
            except Exception as error:
                detail = " ".join(str(error).split())[:300]
                logger.warning(
                    "LLM call failed (%d/%d): %s%s",
                    attempt,
                    TRIES,
                    type(error).__name__,
                    f": {detail}" if detail else "",
                )
                if attempt < TRIES:
                    await asyncio.sleep(self.pause * attempt)
        return None


async def main(role: str) -> None:
    provider = os.environ.get("L2_DRAFT_PROVIDER", "").strip().casefold()
    if provider != "openrouter":
        raise ValueError("Воркерам очереди нужен L2_DRAFT_PROVIDER=openrouter")
    try:
        slots = int(os.environ.get("LLM_WORKER_SLOTS", "4"))
    except ValueError:
        raise ValueError("Некорректный LLM_WORKER_SLOTS") from None
    if slots < 1:
        raise ValueError("Некорректный LLM_WORKER_SLOTS")
    redis_url = os.environ.get("REDIS_URL", "").strip()
    if not redis_url:
        raise ValueError("Воркерам очереди нужен REDIS_URL")
    models = ModelSettings.from_env()
    models.warn_if_decision_is_unusual()
    try:
        redis = Redis.from_url(redis_url, decode_responses=True, protocol=2)
    except ValueError:
        raise ValueError("Некорректный REDIS_URL") from None
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for name in (signal.SIGINT, signal.SIGTERM):
        signal.signal(name, lambda *_: loop.call_soon_threadsafe(stop.set))
    logger.info("Worker started: role=%s slots=%d", role, slots)
    async with redis:
        await Worker(redis, role, models).run(stop, slots)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if len(sys.argv) != 2 or sys.argv[1] not in STREAMS:
        sys.exit("Укажите роль: generate или verify")
    asyncio.run(main(sys.argv[1]))
