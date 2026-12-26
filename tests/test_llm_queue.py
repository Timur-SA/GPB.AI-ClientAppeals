"""Очереди к нейросети: FAQ с проверкой, черновик L2 и работа при сбоях."""

import asyncio
import json
import sqlite3
from contextlib import closing
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from traceback import format_exception
from typing import Any
from unittest.mock import AsyncMock, Mock
from uuid import UUID, uuid4

import pytest
from fastapi.testclient import TestClient
from pipeline.agent_intake.cabinet import OperatorDesk
from pipeline.agent_intake.crm import MockCRM
from pipeline.agent_intake.history import SQLiteHistory
from pipeline.agent_intake.main import create_app
from pipeline.agent_intake.replies import client_reply
from pipeline.agent_intake.schemas import IncomingMessage
from pipeline.agent_intake.service import IntakeService
from pipeline.agent_intake.sessions import Sessions
from pipeline.agent_intake.tickets import EscalateTicketRequest, TicketRepository
from pipeline.agent_intake.tools import PREPARE_TEXT
from pipeline.answers import build_faq_answer
from pipeline.DataModels import AgentState, Channel, Classification, Complexity, Priority
from pipeline.llm_queue.dispatcher import Dispatcher
from pipeline.llm_queue.faq import check_answer_decisions, decision_questions, decision_state
from pipeline.llm_queue.messages import (
    FAQ_GENERATE,
    FAQ_VERIFY,
    L2_DRAFT,
    RESULTS,
    FaqJob,
    JobResult,
    SourceChunk,
)
from pipeline.llm_queue.store import JobStore
from pipeline.llm_queue.worker import Worker
from pipeline.llm_queue.worker import main as worker_main
from pipeline.orchestrator.build import build_graph
from pipeline.orchestrator.costs import record_external_token_usage
from pipeline.orchestrator.traces import TraceRepository
from pipeline.retrieval.chunks import DEFAULT_SOURCE, Chunk, SearchResult, load_chunks
from redis.exceptions import ConnectionError as RedisDown

fakeredis: Any = pytest.importorskip("fakeredis")
np: Any = pytest.importorskip("numpy")

QUESTION = "Подскажите, сколько стоит перевод по СБП?"
L2_QUESTION = "Какой лимит на переводы по СБП?"
OK = json.dumps(
    {
        "verdict": "valid",
        "draft_index": 0,
        "remark": "",
        "criteria": {
            "answers_question": True,
            "factually_supported": True,
            "entities_preserved": True,
        },
    }
)


def bad(remark: str) -> str:
    return json.dumps(
        {
            "verdict": "no_answer",
            "draft_index": 0,
            "remark": remark,
            "criteria": {
                "answers_question": False,
                "factually_supported": False,
                "entities_preserved": False,
            },
        },
        ensure_ascii=False,
    )


def faq_chunk() -> Chunk:
    return next(c for c in load_chunks(DEFAULT_SOURCE) if c.chunk_id == "faq-v1.0-2-1")


SUPPORTED_DRAFT = f"Спасибо за обращение. {faq_chunk().section} " + " ".join(
    faq_chunk().text.split("\n\n", 2)[2].split()
)


class FakeLLM:
    """Отвечает по очереди заготовленными текстами. Исключение в списке — сбой запроса."""

    def __init__(self, *answers: str | Exception) -> None:
        self.answers = list(answers)
        self.prompts: list[str] = []

    def complete(self, system: str, user: str) -> str:
        self.prompts.append(user)
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    def generate(self, context: object) -> str:
        try:
            text = self.complete("", str(context))
        except Exception:
            record_external_token_usage(
                input_tokens=None,
                output_tokens=None,
                input_rub_per_million=None,
                output_rub_per_million=None,
            )
            raise
        record_external_token_usage(
            input_tokens=10,
            output_tokens=4,
            input_rub_per_million=Decimal(1000),
            output_rub_per_million=Decimal(1000),
        )
        return text


class FakeModels:
    """Один FakeLLM на все роли для простых тестовых сценариев."""

    def __init__(self, llm: FakeLLM, decision: Any | None = None) -> None:
        self.generation = (llm,)
        self.decision = decision or llm
        self.summary = llm

    @property
    def primary_generation(self) -> FakeLLM:
        return self.generation[0]


class Bench:
    """Сервис с настоящим графом и базой. Поиск и классификатор заменены."""

    def __init__(self, path: Path, *, complexity: Complexity = Complexity.SIMPLE) -> None:
        self.path = path
        history = SQLiteHistory(path)
        self.tickets = TicketRepository(path)
        self.jobs = JobStore(path)
        self.desk = OperatorDesk(path)
        self.traces = TraceRepository(path)
        sessions = Sessions(path)
        search = Mock()
        search.search_with_vector.return_value = (
            [SearchResult(chunk=faq_chunk(), score=1, bm25_score=1, dense_score=1)],
            np.array([1.0]),
        )
        search.encoder.identity = "contract-test"
        admission = Mock(threshold=0.5)
        admission.score.return_value = 1.0
        classifier = Mock()
        classifier.classify.return_value = Classification(
            category="payments_transfers",
            subcategory="sbp_limit",
            complexity=complexity,
            priority=Priority.NORMAL,
            confidence=0.95,
            source="sklearn",
        )
        self.inline_drafts: list[object] = []
        graph = build_graph(
            history=history,
            crm=MockCRM(),
            tickets=self.tickets,
            classifier=classifier,
            retrieval=search,
            reranker=Mock(score=Mock(return_value=[1.0])),
            answerability=admission,
            l2_draft_generator=self._inline_draft,
            llm_jobs=self.jobs,
        )
        for part in (history, self.tickets, self.traces, sessions, self.desk, self.jobs):
            part.initialize()
        self.service = IntakeService(
            history, MockCRM(), graph=graph, traces=self.traces, sessions=sessions
        )
        server = fakeredis.FakeServer()
        self.redis = fakeredis.FakeRedis(server=server, decode_responses=True, protocol=2)
        self.server = server
        self.dispatcher = Dispatcher(self.redis, self.jobs, block_ms=1)

    def _inline_draft(self, context: object) -> str:
        self.inline_drafts.append(context)
        return "Черновик без очереди."

    def send(self, text: str = QUESTION, *, inline: bool = False) -> AgentState:
        return self.service.accept(
            IncomingMessage(
                text=text,
                channel=Channel.WEB_CHAT,
                client_id="demo-standard",
                attachments_meta=[],
                timestamp=datetime.now(UTC),
                request_id=uuid4(),
            ),
            inline=inline,
        )

    def work(self, role: str, llm: FakeLLM, *, decision: Any | None = None) -> None:
        """Разбирает всё, что сейчас лежит в очередях роли."""

        async def drain() -> None:
            redis = fakeredis.FakeAsyncRedis(server=self.server, decode_responses=True, protocol=2)
            worker: Any = Worker(redis, role, FakeModels(llm, decision), pause=0)  # ty: ignore[invalid-argument-type]
            await worker._create_groups()
            while any([await redis.xlen(stream) for stream in worker.streams]):
                for item in await worker._take("test"):
                    await worker._handle(*item)
            await redis.aclose()

        asyncio.run(drain())

    def ticket(self, state: AgentState) -> Any:
        return next(
            t for t in self.desk.tickets(10).tickets if str(t.request_id) == state.request_id
        )

    def age(self, seconds: int) -> None:
        with closing(sqlite3.connect(self.path)) as connection, connection:
            connection.execute("UPDATE llm_jobs SET created_at = created_at - ?", (seconds,))


@pytest.fixture
def bench(tmp_path: Path) -> Bench:
    return Bench(tmp_path / "agent.sqlite3")


@pytest.fixture
def l2(tmp_path: Path) -> Bench:
    return Bench(tmp_path / "agent.sqlite3", complexity=Complexity.COMPLEX)


def test_faq_is_queued_generated_verified_and_sent(bench: Bench) -> None:
    state = bench.send()
    assert (state.decision, state.ticket_status, state.reply_sent) == ("auto", "queued", False)
    assert client_reply(state).startswith("Обращение принято. Готовим ответ")
    waiting = bench.ticket(state)
    assert (waiting.route, waiting.status, waiting.reply) == ("auto", "queued", None)
    assert bench.desk.tickets(10).open_total == 1

    bench.dispatcher.step()
    assert bench.redis.xlen(FAQ_GENERATE) == 1
    body = faq_chunk().text.split("\n\n", 2)[2].strip()
    bench.work("generate", FakeLLM())  # FAQ-черновик берётся из статьи без вызова модели
    assert (bench.redis.xlen(FAQ_GENERATE), bench.redis.xlen(FAQ_VERIFY)) == (0, 1)
    bench.work("verify", FakeLLM(OK))
    bench.dispatcher.step()

    done = bench.ticket(state)
    assert (done.route, done.status, done.llm_status) == ("auto", "auto-resolved", "ready")
    assert done.reply.startswith(body)
    assert "Источник:" in done.reply
    assert bench.redis.xlen(RESULTS) == 0


def test_rejected_answer_returns_to_generation_with_remark(bench: Bench) -> None:
    state = bench.send()
    bench.dispatcher.step()
    bench.work("generate", FakeLLM())  # FAQ-черновик
    bench.work("verify", FakeLLM(bad("Потеряно условие про лимит.")))

    second = FakeLLM(faq_chunk().text.split("\n\n", 2)[2].strip())
    bench.work("generate", second)
    assert "Потеряно условие про лимит." in second.prompts[0]
    assert faq_chunk().text.split("\n\n", 2)[2].strip() in second.prompts[0]
    bench.work("verify", FakeLLM(OK))
    bench.dispatcher.step()
    assert bench.ticket(state).status == "auto-resolved"


def test_answer_rejected_twice_goes_to_operator(bench: Bench) -> None:
    state = bench.send()
    bench.dispatcher.step()
    bench.work("generate", FakeLLM())  # FAQ-черновик
    bench.work("verify", FakeLLM(bad("Ответ не из статьи.")))
    bench.work("generate", FakeLLM("Неверный ответ."))
    bench.work("verify", FakeLLM(bad("Ответ не из статьи.")))
    bench.dispatcher.step()

    ticket = bench.ticket(state)
    assert (ticket.route, ticket.status, ticket.llm_status) == ("l2", "open", "rejected")
    assert ticket.reply is None
    assert "Справка для сотрудника." in ticket.draft


def test_exact_faq_question_uses_typical_answer_without_generation(bench: Bench) -> None:
    question = faq_chunk().text.split("\n\n", 2)[1].strip()
    state = bench.send(question)
    bench.dispatcher.step()
    bench.work("generate", FakeLLM())  # любое обращение к модели упадёт
    bench.work("verify", FakeLLM(OK))
    bench.dispatcher.step()
    expected = build_faq_answer(faq_chunk())
    assert expected is not None
    assert bench.ticket(state).reply == expected.text


@pytest.mark.parametrize("failure", ["generate", "verify", "nonsense", "expired"])
def test_llm_failure_is_fail_closed_to_l2(bench: Bench, failure: str) -> None:
    state = bench.send()
    down = [RuntimeError("down")] * 3
    if failure == "expired":
        bench.age(100)
    else:
        bench.dispatcher.step()
        if failure == "verify":
            bench.work("generate", FakeLLM())
            bench.work("verify", FakeLLM(*down))
        elif failure == "nonsense":
            bench.work("generate", FakeLLM())
            bench.work("verify", FakeLLM("Отлично!", "Отлично!", "Отлично!"))
        else:
            bench.work("generate", FakeLLM())
            bench.work("verify", FakeLLM(bad("Нужна большая модель.")))
            bench.work("generate", FakeLLM(*down))
    bench.dispatcher.step()
    ticket = bench.ticket(state)
    assert (ticket.route, ticket.status) == ("l2", "open")
    assert ticket.reply is None


def test_rules_have_the_last_word_over_llm(bench: Bench) -> None:
    state = bench.send()
    bench.jobs.finish(
        JobResult(
            request_id=UUID(state.request_id), outcome="ready", text="Комиссия составит 999 рублей."
        )
    )
    ticket = bench.ticket(state)
    assert (ticket.route, ticket.status) == ("l2", "open")
    assert ticket.reply is None


def test_operator_can_take_queued_answer_over(bench: Bench) -> None:
    state = bench.send()
    key = UUID(state.request_id)
    bench.tickets.escalate(
        key,
        EscalateTicketRequest(
            reason="operator_request", priority=Priority.HIGH, summary="", draft=""
        ),
    )
    bench.jobs.finish(JobResult(request_id=key, outcome="ready", text="Поздний ответ."))
    ticket = bench.ticket(state)
    assert (ticket.route, ticket.status, ticket.reply) == ("hitl", "open", None)


def test_l2_draft_replaces_regulation_text(l2: Bench) -> None:
    state = l2.send(L2_QUESTION)
    before = l2.ticket(state)
    assert (state.decision, before.llm_status) == ("l2", "queued")
    assert before.draft and not l2.inline_drafts
    request_id = UUID(state.request_id)
    pending = l2.jobs.draft_usage(request_id)
    assert pending is not None and pending["external_call_count"] is None
    l2.dispatcher.step()
    assert l2.redis.xlen(L2_DRAFT) == 1
    l2.work("generate", FakeLLM(SUPPORTED_DRAFT))
    [(_, fields)] = l2.redis.xrange(RESULTS)
    result = JobResult.model_validate_json(fields["job"])
    l2.dispatcher.step()
    after = l2.ticket(state)
    note = "\n\nСправка для сотрудника."
    assert after.draft == SUPPORTED_DRAFT + note + before.draft.split(note)[1]
    assert (after.status, after.llm_status) == ("open", "ready")
    assert after.reply is None and after.answered_at is None
    assert not l2.jobs.finish(result)
    assert l2.jobs.draft_usage(request_id) == {
        "cost_scope": "external_calls_only",
        "cost_status": "calculated_from_usage",
        "cost_rub": 0.014,
        "external_call_count": 1,
        "prompt_tokens": 10,
        "completion_tokens": 4,
    }
    with TestClient(create_app(l2.path, profile="stub")) as client:
        trace = client.get(f"/v1/requests/{request_id}/trace").json()["trace"]
    assert trace[-1]["details"]["external_call_count"] == 1
    assert trace[-1]["details"]["completion_tokens"] == 4
    assert not trace[-1]["details"]["reply_sent"]


def test_late_draft_does_not_touch_answered_ticket(l2: Bench) -> None:
    state = l2.send(L2_QUESTION)
    key, draft = UUID(state.request_id), l2.ticket(state).draft
    l2.desk.reply(key, "Ответ оператора")
    assert l2.jobs.finish(JobResult(request_id=key, outcome="ready", text=SUPPORTED_DRAFT))
    assert not l2.jobs.finish(JobResult(request_id=key, outcome="ready", text=SUPPORTED_DRAFT))
    assert l2.ticket(state).draft == draft


def test_newer_draft_is_preserved(l2: Bench) -> None:
    state = l2.send(L2_QUESTION)
    edited = "Новый черновик специалиста."
    with closing(sqlite3.connect(l2.path)) as connection, connection:
        connection.execute(
            "UPDATE tickets SET draft = ? WHERE request_id = ?", (edited, state.request_id)
        )
    l2.jobs.finish(
        JobResult(request_id=UUID(state.request_id), outcome="ready", text=SUPPORTED_DRAFT)
    )
    assert l2.ticket(state).draft == edited


def test_dispatcher_rejects_unchecked_l2_result(l2: Bench) -> None:
    state = l2.send(L2_QUESTION)
    initial = l2.ticket(state).draft
    l2.jobs.finish(
        JobResult(
            request_id=UUID(state.request_id),
            outcome="ready",
            text="Комиссия составит 999 рублей. Перейдите по ссылке https://example.test.",
        )
    )
    assert l2.ticket(state).draft == initial
    assert l2.ticket(state).llm_status == "rejected"


def test_queue_write_failure_keeps_l2_ticket(
    l2: Bench, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(
        l2.jobs, "add_draft", Mock(side_effect=sqlite3.OperationalError("hidden database context"))
    )
    state = l2.send(L2_QUESTION)
    assert state.decision == "l2"
    assert l2.ticket(state).draft
    assert not l2.jobs.unpublished()
    assert "hidden database context" not in caplog.text


def test_worker_logs_llm_failure_detail(l2: Bench, caplog: pytest.LogCaptureFixture) -> None:
    l2.send(L2_QUESTION)
    l2.dispatcher.step()
    with caplog.at_level("WARNING"):
        l2.work("generate", FakeLLM(*[RuntimeError("HTTP 401: invalid_api_key")] * 3))

    assert "LLM call failed (3/3): RuntimeError: HTTP 401: invalid_api_key" in caplog.text


@pytest.mark.parametrize("provider_fails", [True, False])
def test_l2_preserves_local_draft_during_redis_outage_and_worker_failure(
    l2: Bench, provider_fails: bool
) -> None:
    state = l2.send(L2_QUESTION)
    initial = l2.ticket(state).draft
    l2.server.connected = False
    with pytest.raises(RedisDown):
        l2.dispatcher.step()
    assert l2.ticket(state).draft == initial
    assert len(l2.jobs.unpublished()) == 1
    l2.server.connected = True
    l2.dispatcher.step()
    if provider_fails:
        l2.work("generate", FakeLLM(*[RuntimeError("sensitive provider error")] * 3))
    else:
        l2.age(901)
    l2.dispatcher.step()
    assert l2.ticket(state).draft == initial
    request_id = UUID(state.request_id)
    assert l2.jobs.status(request_id) == "failed"
    usage = l2.jobs.draft_usage(request_id)
    assert usage is not None
    assert usage["external_call_count"] == (3 if provider_fails else None)
    assert usage["prompt_tokens"] is None
    assert not l2.jobs.finish(
        JobResult(request_id=request_id, outcome="ready", text=SUPPORTED_DRAFT)
    )


def test_batch_mode_does_not_use_queues(bench: Bench, tmp_path: Path) -> None:
    state = bench.send(inline=True)
    assert (state.ticket_status, state.reply_sent) == ("auto-resolved", True)
    complex_bench = Bench(tmp_path / "complex.sqlite3", complexity=Complexity.COMPLEX)
    ticket = complex_bench.ticket(complex_bench.send(L2_QUESTION, inline=True))
    assert ticket.draft
    assert not complex_bench.inline_drafts
    assert not bench.jobs.unpublished() and not complex_bench.jobs.unpublished()


def test_job_waits_in_database_while_redis_is_down(bench: Bench) -> None:
    bench.send()
    bench.server.connected = False
    with pytest.raises(RedisDown):
        bench.dispatcher.step()
    assert len(bench.jobs.unpublished()) == 1
    bench.server.connected = True
    bench.dispatcher.step()
    assert bench.redis.xlen(FAQ_GENERATE) == 1
    assert not bench.jobs.unpublished()


def test_job_of_crashed_worker_is_taken_by_another(
    bench: Bench, monkeypatch: pytest.MonkeyPatch
) -> None:
    bench.send()
    bench.dispatcher.step()
    bench.redis.xgroup_create(FAQ_GENERATE, "llm", "0")
    assert bench.redis.xreadgroup("llm", "crashed", {FAQ_GENERATE: ">"}, count=1)
    monkeypatch.setattr("pipeline.llm_queue.worker.ABANDONED_MS", 0)
    bench.work("generate", FakeLLM("Ответ."))
    assert bench.redis.xlen(FAQ_VERIFY) == 1


def test_verify_uses_decisions_api_answers(bench: Bench) -> None:
    state = bench.send()
    bench.dispatcher.step()
    bench.work("generate", FakeLLM())

    class DecisionClient:
        uses_decisions_api = True

        def __init__(self) -> None:
            self.request: tuple[object, dict[str, object]] | None = None

        def decide(self, state: object, questions: dict[str, object]) -> dict[str, object]:
            self.request = (state, questions)
            return {
                "verdict": {"type": "choice", "choice": "valid", "confidence": 0.9},
                "answers_question": {"type": "noul", "noul": 0.95},
                "factually_supported": {"type": "noul", "noul": 0.9},
                "entities_preserved": {"type": "noul", "noul": 0.8},
            }

    decision = DecisionClient()
    bench.work("verify", FakeLLM(), decision=decision)
    bench.dispatcher.step()

    assert bench.ticket(state).status == "auto-resolved"
    assert decision.request is not None
    _, questions = decision.request
    assert questions["verdict"]["type"] == "choice"
    assert questions["answers_question"]["type"] == "noul"


def test_answer_decision_parser_rejects_non_binary_noul(bench: Bench) -> None:
    job = FaqJob(
        request_id=uuid4(),
        question="Какой лимит?",
        sources=[SourceChunk(chunk_id="faq-1", section="Раздел", text="Лимит 1 млн.")],
        faq_question="Какой лимит?",
        faq_answer="Лимит 1 млн.",
        draft="Лимит 1 млн.",
    )
    assert decision_state(job)["вопрос_клиента"] == "Какой лимит?"
    assert decision_questions()["verdict"]["type"] == "choice"

    def decide(_: object, __: dict[str, object]) -> dict[str, object]:
        return {
            "verdict": {"type": "choice", "choice": "valid"},
            "answers_question": {"type": "noul", "noul": "yes"},
            "factually_supported": {"type": "noul", "noul": 0.9},
            "entities_preserved": {"type": "noul", "noul": 0.9},
        }

    with pytest.raises(ValueError, match="вероятностью"):
        check_answer_decisions(job, decide)


def test_queue_carries_no_unmasked_card(l2: Bench) -> None:
    number = "4111 1111 1111 1111"
    assert number not in PREPARE_TEXT.invoke({"text": number}).text_l2
    unmasked = l2.send(f"Какой лимит на переводы по СБП с карты {number}?")
    assert unmasked.decision == "escalated"
    l2.send("Какой лимит на переводы по СБП с карты **** 1234? Почта card@example.test.")
    l2.dispatcher.step()
    [(_, fields)] = l2.redis.xrange(L2_DRAFT)
    assert all(secret not in str(fields) for secret in ("4111 1111", "1234", "card@example.test"))


@pytest.mark.parametrize("role", ["generate", "verify"])
@pytest.mark.parametrize("provider", [None, "", "rules", "unknown", "openrouter"])
def test_worker_requires_explicit_openrouter(
    role: str, provider: str | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    if provider is None:
        monkeypatch.delenv("L2_DRAFT_PROVIDER", raising=False)
    else:
        monkeypatch.setenv("L2_DRAFT_PROVIDER", provider)
    monkeypatch.setenv("OPENROUTER_API_KEY", "local-test-key")
    monkeypatch.setenv("OPENROUTER_MODEL", "local-test-model")
    monkeypatch.setenv("REDIS_URL", "redis://local-test.invalid")
    redis = Mock(return_value=AsyncMock())
    run = AsyncMock()
    monkeypatch.setattr("pipeline.llm_queue.worker.Redis.from_url", redis)
    monkeypatch.setattr("pipeline.llm_queue.worker.Worker.run", run)
    monkeypatch.setattr("pipeline.llm_queue.worker.signal.signal", Mock())
    if provider == "openrouter":
        asyncio.run(worker_main(role))
        redis.assert_called_once()
        run.assert_awaited_once()
    else:
        with pytest.raises(ValueError, match="L2_DRAFT_PROVIDER=openrouter"):
            asyncio.run(worker_main(role))
        redis.assert_not_called()
        run.assert_not_awaited()


@pytest.mark.parametrize(
    ("setting", "value"),
    [
        ("REDIS_URL", ""),
        ("REDIS_URL", "redis://localhost:hidden-redis-port"),
        ("LLM_WORKER_SLOTS", "hidden-slots-value"),
        ("LLM_WORKER_SLOTS", "0"),
    ],
)
def test_invalid_worker_config_errors_hide_config_values(
    setting: str, value: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("L2_DRAFT_PROVIDER", "openrouter")
    monkeypatch.setenv("OPENROUTER_API_KEY", "local-test-key")
    monkeypatch.setenv("OPENROUTER_MODEL", "local-test-model")
    monkeypatch.setenv("REDIS_URL", "redis://localhost:6379/0")
    monkeypatch.setenv(setting, value)
    with pytest.raises(ValueError, match=setting) as error:
        asyncio.run(worker_main("generate"))
    output = "".join(format_exception(error.value))
    assert "hidden-redis-port" not in output
    assert "hidden-slots-value" not in output
