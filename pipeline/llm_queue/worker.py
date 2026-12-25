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

from redis.asyncio import Redis
from redis.exceptions import RedisError, ResponseError

from .faq import check_answer, generate_answer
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
                remaining = job.expires_at - time.time()
                try:
                    if remaining <= 0:
                        raise TimeoutError
                    # Claim each phase before even entering the model thread. Redis
                    # message IDs change across outbox retries. A lost worker after
                    # a claim must time out to L2, never repeat a paid call.
                    phase = f"{stream}:{job.request_id}:{int(job.faq_tried)}"
                    async with asyncio.timeout(remaining):
                        if await self.redis.set(
                            f"faq:started:{phase}", "1", nx=True, px=int(remaining * 1000) + 1000
                        ):
                            target, message = await step(job)
                        else:
                            target, message = None, None
                except TimeoutError:
                    target, message = (
                        RESULTS,
                        JobResult(request_id=job.request_id, outcome="failed"),
                    )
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
        verdict = await self._ask(check_answer, job, self.models.decision.complete_json)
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
            return RESULTS, JobResult(
                request_id=job.request_id, outcome="ready", verified=True, text=job.draft
            )
        # "summarize" is a rejection too. The sole replacement must pass verification.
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
        text = await self._ask(self.models.summary.generate, job.context)
        return RESULTS, JobResult(
            request_id=job.request_id, outcome="ready" if text else "failed", text=text or ""
        )

    async def _ask(self, call: Any, *arguments: Any) -> Any:
        """Вызывает LLM в потоке, повторяет при сбое. None — все попытки неудачны."""
        attempts = 1 if call in (generate_answer, check_answer) else TRIES
        for attempt in range(1, attempts + 1):
            try:
                return await asyncio.to_thread(call, *arguments)
            except Exception as error:
                logger.warning(
                    "LLM call failed (%d/%d): %s", attempt, attempts, type(error).__name__
                )
                if attempt < attempts:
                    await asyncio.sleep(self.pause * attempt)
        return None


async def main(role: str) -> None:
    models = ModelSettings.from_env()
    slots = int(os.environ.get("LLM_WORKER_SLOTS", "4"))
    redis = Redis.from_url(os.environ["REDIS_URL"], decode_responses=True, protocol=2)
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
