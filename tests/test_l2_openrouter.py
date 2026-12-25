import io
import json
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from unittest.mock import Mock
from uuid import UUID, uuid4

import pytest
from pipeline.agent_intake.crm import MockCRM
from pipeline.agent_intake.history import SQLiteHistory
from pipeline.agent_intake.tickets import TicketRepository
from pipeline.DataModels import PENDING_DECISION, AgentState, Channel
from pipeline.l2.briefing import DraftContext, build_l2_briefing
from pipeline.l2.openrouter import (
    OpenRouterConfig,
    OpenRouterDraftGenerator,
    draft_generator_from_env,
)
from pipeline.orchestrator.build import build_graph
from pydantic import HttpUrl


@dataclass(frozen=True)
class Chunk:
    chunk_id: str = "transfers-v1.0-4"
    product: str = "payments_transfers"
    version: str = "1.0"
    section: str = "4. Возврат и розыск перевода"
    source_url: HttpUrl = HttpUrl("https://example.test/guide")
    text: str = (
        "4. Возврат и розыск перевода\n\n"
        "Если перевод не дошёл, специалист проверяет статус операции."
    )


@pytest.fixture(autouse=True)
def isolated_budget(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENROUTER_BUDGET_DB", str(tmp_path / "test.db"))
    monkeypatch.setenv("OPENROUTER_BUDGET_MICROUSD", "20")
    monkeypatch.setenv("OPENROUTER_MAX_CALL_MICROUSD", "10")


def openrouter_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("L2_DRAFT_PROVIDER", "openrouter")
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test-secret")
    monkeypatch.setenv("OPENROUTER_MODEL", "openai/test-model")
    monkeypatch.setenv("OPENROUTER_BASE_URL", "https://openrouter.example.test/api/v1")
    monkeypatch.setenv("OPENROUTER_TIMEOUT_SEC", "7")


def test_openrouter_config_requires_key_model_and_https(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    openrouter_env(monkeypatch)
    config = OpenRouterConfig.from_env()
    assert config.model == "openai/test-model"
    assert config.base_url == "https://openrouter.example.test/api/v1"
    assert config.timeout_seconds == 7
    assert "sk-or-test-secret" not in repr(config)

    monkeypatch.setenv("OPENROUTER_BASE_URL", "http://insecure.example.test/api/v1")
    with pytest.raises(ValueError, match="OPENROUTER_API_KEY"):
        OpenRouterConfig.from_env()

    monkeypatch.setenv("OPENROUTER_BASE_URL", "https://openrouter.example.test/api/v1")
    monkeypatch.delenv("OPENROUTER_API_KEY")
    with pytest.raises(ValueError, match="OPENROUTER_API_KEY"):
        OpenRouterConfig.from_env()


def test_draft_generator_from_env_defaults_to_rules(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("L2_DRAFT_PROVIDER", raising=False)
    assert draft_generator_from_env() is None

    monkeypatch.setenv("L2_DRAFT_PROVIDER", "unknown")
    with pytest.raises(ValueError, match="L2_DRAFT_PROVIDER"):
        draft_generator_from_env()


def test_openrouter_generator_posts_chat_completion_and_returns_content(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    openrouter_env(monkeypatch)
    generator = OpenRouterDraftGenerator(OpenRouterConfig.from_env())
    opener = Mock()
    opener.open.return_value = io.BytesIO(
        json.dumps(
            {"choices": [{"message": {"content": "  Проверьте статус перевода.  "}}]}
        ).encode("utf-8")
    )
    monkeypatch.setattr("pipeline.l2.openrouter.build_opener", lambda *_: opener)

    context = DraftContext(
        client_text="Перевод не дошёл, списали 3 500 RUB.",
        facts="Суммы — 3 500 RUB.",
        reference=None,
        regulation_excerpt=None,
    )
    assert generator(context) == "Проверьте статус перевода."

    args, kwargs = opener.open.call_args
    request = args[0]
    assert request.full_url == "https://openrouter.example.test/api/v1/chat/completions"
    assert request.get_method() == "POST"
    assert request.get_header("Authorization") == "Bearer sk-or-test-secret"
    assert kwargs["timeout"] == 7
    payload = json.loads(request.data)
    assert payload["model"] == "openai/test-model"
    assert payload["max_tokens"] == 1024
    assert payload["reasoning"] == {"enabled": False}
    user_prompt = payload["messages"][1]["content"]
    assert "Перевод не дошёл" in user_prompt
    assert "Извлечённые факты" in user_prompt
    assert "Проверенный регламент" in user_prompt


def test_build_l2_briefing_reuses_entities_and_reference_for_generated_draft() -> None:
    received: list[DraftContext] = []

    def generate(context: DraftContext) -> str:
        received.append(context)
        return "Черновик от OpenRouter: проверьте статус перевода."

    result = build_l2_briefing(
        "Перевод не дошёл. 12 декабря списали 3 500 ₽ с карты **** 1234.",
        {},
        [Chunk()],
        draft_generator=generate,
    )

    assert result.reference is not None
    assert result.reference.chunk_id == "transfers-v1.0-4"
    assert result.entities.amounts[0].amount == Decimal("3500")
    assert "Перевод не дошёл" in result.summary
    assert result.draft.startswith("Черновик от OpenRouter")
    assert "Справка для сотрудника." in result.draft
    assert "https://example.test/guide" in result.draft
    (context,) = received
    assert context.reference is not None and context.reference.chunk_id == "transfers-v1.0-4"
    assert "проверяет статус операции" in (context.regulation_excerpt or "")
    assert "3 500 RUB" in context.facts


def test_generated_draft_falls_back_to_rules_on_provider_failure() -> None:
    def fail(context: DraftContext) -> str:
        raise RuntimeError("OpenRouter request failed")

    result = build_l2_briefing(
        "Перевод не дошёл.",
        {},
        [Chunk()],
        draft_generator=fail,
    )

    assert "проверяет статус операции" in result.draft
    assert result.reference is not None


def test_l2_node_uses_configured_generator_end_to_end(tmp_path: Path) -> None:
    path = tmp_path / "agent.sqlite3"
    history = SQLiteHistory(path)
    history.initialize()
    tickets = TicketRepository(path)
    graph = build_graph(
        history=history,
        crm=MockCRM(),
        tickets=tickets,
        l2_draft_generator=lambda context: "Сгенерированный черновик L2.",
    )
    state = AgentState(
        request_id=str(uuid4()),
        channel=Channel.WEB_CHAT,
        client_id="test-client",
        attachments_meta=[],
        timestamp=datetime(2026, 12, 25, 12, 0, tzinfo=UTC),
        history=[],
        text_raw="Хочу досрочно погасить кредит",
        text_model="",
        mask_map={},
        decision=PENDING_DECISION,
        reasons=[],
    )

    final = graph.run(state)

    assert final.decision == "l2"
    ticket = tickets.get(UUID(final.request_id))
    assert ticket.draft.startswith("Сгенерированный черновик L2.")
    assert "Справка для сотрудника." in ticket.draft


def test_openrouter_config_reads_reasoning_and_max_tokens(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    openrouter_env(monkeypatch)
    monkeypatch.setenv("OPENROUTER_MAX_TOKENS", "2048")
    monkeypatch.setenv("OPENROUTER_REASONING", "low")
    config = OpenRouterConfig.from_env()
    assert config.max_tokens == 2048
    assert config.reasoning == "low"

    monkeypatch.setenv("OPENROUTER_REASONING", "turbo")
    with pytest.raises(ValueError, match="OPENROUTER_API_KEY"):
        OpenRouterConfig.from_env()

    monkeypatch.setenv("OPENROUTER_REASONING", "off")
    monkeypatch.setenv("OPENROUTER_MAX_TOKENS", "0")
    with pytest.raises(ValueError, match="OPENROUTER_API_KEY"):
        OpenRouterConfig.from_env()


def test_openrouter_generator_joins_content_parts(monkeypatch: pytest.MonkeyPatch) -> None:
    openrouter_env(monkeypatch)
    generator = OpenRouterDraftGenerator(OpenRouterConfig.from_env())
    opener = Mock()
    opener.open.return_value = io.BytesIO(
        json.dumps(
            {
                "choices": [
                    {
                        "message": {
                            "content": [
                                {"type": "text", "text": "Проверьте"},
                                {"type": "text", "text": "статус перевода."},
                            ]
                        }
                    }
                ]
            }
        ).encode("utf-8")
    )
    monkeypatch.setattr("pipeline.l2.openrouter.build_opener", lambda *_: opener)
    context = DraftContext(
        client_text="Перевод не дошёл.",
        facts="",
        reference=None,
        regulation_excerpt=None,
    )
    assert generator(context) == "Проверьте\nстатус перевода."


def test_openrouter_generator_logs_empty_content_with_reasoning(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    openrouter_env(monkeypatch)
    generator = OpenRouterDraftGenerator(OpenRouterConfig.from_env())
    opener = Mock()
    opener.open.return_value = io.BytesIO(
        json.dumps(
            {
                "choices": [
                    {
                        "message": {"content": None, "reasoning": "Думаю..."},
                        "finish_reason": "length",
                    }
                ],
                "usage": {"completion_tokens": 512},
            }
        ).encode("utf-8")
    )
    monkeypatch.setattr("pipeline.l2.openrouter.build_opener", lambda *_: opener)
    context = DraftContext(
        client_text="Перевод не дошёл.",
        facts="",
        reference=None,
        regulation_excerpt=None,
    )
    with caplog.at_level("WARNING"), pytest.raises(RuntimeError, match="empty draft"):
        generator(context)
    assert "finish_reason=length" in caplog.text
    assert "reasoning_chars=8" in caplog.text


def test_openrouter_budget_blocks_before_http_and_counts_failures(monkeypatch):
    from pipeline.l2.budget import NoBudget

    openrouter_env(monkeypatch)
    generator = OpenRouterDraftGenerator(OpenRouterConfig.from_env())
    opener = Mock()
    opener.open.side_effect = TimeoutError()
    monkeypatch.setattr("pipeline.l2.openrouter.build_opener", lambda *_: opener)
    for _ in range(2):
        with pytest.raises(RuntimeError, match="request failed"):
            generator.complete("s", "u")
    with pytest.raises(NoBudget):
        generator.complete("s", "u")
    monkeypatch.setenv("OPENROUTER_BUDGET_MICROUSD", "8000001")
    with pytest.raises(NoBudget):
        generator.complete_json("s", "u")
    assert opener.open.call_count == 2


def test_concurrent_reservations_share_one_limit():
    from concurrent.futures import ThreadPoolExecutor

    from pipeline.l2.budget import NoBudget, reserve_call

    def attempt(_):
        try:
            reserve_call()
        except NoBudget:
            return False
        return True

    with ThreadPoolExecutor(max_workers=4) as pool:
        assert sum(pool.map(attempt, range(10))) == 2
