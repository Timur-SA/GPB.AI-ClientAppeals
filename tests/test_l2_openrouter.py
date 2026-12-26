import io
import json
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from unittest.mock import Mock
from urllib.error import HTTPError
from uuid import UUID, uuid4

import pytest
from pipeline.agent_intake.crm import MockCRM
from pipeline.agent_intake.history import SQLiteHistory
from pipeline.agent_intake.tickets import TicketRepository
from pipeline.DataModels import PENDING_DECISION, AgentState, Channel
from pipeline.l2.briefing import DraftContext, build_l2_briefing
from pipeline.l2.openrouter import (
    OpenRouterConfig,
    OpenRouterDecisionsGenerator,
    OpenRouterDraftGenerator,
    draft_generator_from_env,
)
from pipeline.llm_queue.models import ModelSettings
from pipeline.orchestrator.build import build_graph
from pipeline.orchestrator.costs import capture_external_costs, external_cost_details
from pydantic import HttpUrl


@dataclass(frozen=True)
class Chunk:
    chunk_id: str = "transfers-v1.0-4"
    product: str = "payments_transfers"
    version: str = "1.0"
    section: str = "4. Возврат и розыск перевода"
    source_url: HttpUrl = HttpUrl("https://example.test/guide")
    text: str = (
        "4. Возврат и розыск перевода.\n\n"
        "Если перевод не дошёл, специалист проверяет статус операции."
    )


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
        return "Спасибо за обращение. " + " ".join(Chunk().text.split())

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
    assert result.draft.startswith("Спасибо за обращение. 4. Возврат")
    assert "Справка для сотрудника." in result.draft
    assert "https://example.test/guide" in result.draft
    (context,) = received
    assert context.reference is not None and context.reference.chunk_id == "transfers-v1.0-4"
    assert "проверяет статус операции" in (context.regulation_excerpt or "")
    assert "переводы" in context.facts
    assert "3 500" not in context.client_text + context.facts
    assert "1234" not in context.client_text + context.facts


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


def test_l2_with_no_source_does_not_call_configured_generator(tmp_path: Path) -> None:
    path = tmp_path / "agent.sqlite3"
    history = SQLiteHistory(path)
    history.initialize()
    tickets = TicketRepository(path)
    generator = Mock()
    graph = build_graph(
        history=history,
        crm=MockCRM(),
        tickets=tickets,
        l2_draft_generator=generator,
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
    assert "уточнить детали" in ticket.draft
    assert "Справка для сотрудника." in ticket.draft
    generator.assert_not_called()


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


def test_empty_content_keeps_usage_without_logging_reasoning(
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
    with (
        capture_external_costs() as costs,
        caplog.at_level("WARNING"),
        pytest.raises(RuntimeError, match="empty draft"),
    ):
        generator(context)
    assert "empty draft" in caplog.text
    assert "Думаю" not in caplog.text
    assert "512" not in caplog.text
    assert external_cost_details(costs) == {
        "cost_rub": None,
        "cost_scope": "external_calls_only",
        "cost_status": "unknown",
        "external_call_count": 1,
        "prompt_tokens": None,
        "completion_tokens": 512,
    }


@pytest.mark.parametrize(
    "output",
    [
        "Вам гарантирован возврат комиссии завтра.",
        "Здравствуйте, мой телефон 89991234567.",
        "Перейдите по ссылке https://example.test/path",
        "<think>данные клиента</think>",
    ],
)
def test_unsafe_or_ungrounded_output_keeps_local_draft(output: str) -> None:
    text = "Перевод не дошёл."
    local = build_l2_briefing(text, {}, [Chunk()])
    generator = Mock(return_value=output)
    actual = build_l2_briefing(text, {}, [Chunk()], draft_generator=generator)
    generator.assert_called_once()
    assert actual.draft == local.draft


def test_provider_receives_only_anonymized_parts_and_prior_attempts() -> None:
    generator = Mock(return_value="")
    result = build_l2_briefing(
        "Нужен возврат комиссии за перевод, перевод не дошёл. Не начислили кэшбэк.",
        {},
        [Chunk()],
        previous_attempts=("Обновил приложение. Иван Иванович, 123456789",),
        questions=(
            ("Нужен возврат комиссии за перевод, перевод не дошёл", "payments_transfers"),
            ("Не начислили кэшбэк, мой email test@example.test", "cards"),
        ),
        draft_generator=generator,
    )
    (context,) = generator.call_args.args
    assert "обновил приложение" in context.history[0]
    assert "возврат комиссии" in context.questions[0]
    assert "начислили кэшбэк" in context.questions[1]
    assert not any(
        secret in str(context.history + context.questions)
        for secret in ("иван", "123456789", "example.test")
    )
    assert "Предыдущие сообщения" in result.summary


@pytest.mark.parametrize(
    ("question", "provider_allowed"),
    [
        ("Сколько ждать возврат комиссии за международный перевод?", False),
        ("Какой срок возврата комиссии за перевод?", False),
        ("Какой срок возврата комиссии за внутренний перевод?", True),
    ],
)
def test_regulation_scope_must_match_and_qualifications_stay_with_the_draft(
    question: str, provider_allowed: bool
) -> None:
    regulation = Chunk(
        section="Возврат комиссии за перевод",
        text=(
            "Правило возврата комиссии действует только для внутренних переводов. "
            "Возврат комиссии занимает три рабочих дня."
        ),
    )
    partial = "Возврат комиссии занимает три рабочих дня."
    generator = Mock(return_value=partial)
    result = build_l2_briefing(
        question, {}, [regulation], product="payments_transfers", draft_generator=generator
    )
    assert bool(result.reference) is provider_allowed
    assert generator.called is provider_allowed
    if provider_allowed:
        full_excerpt = f"{regulation.section}. {regulation.text}"
        assert result.draft.startswith(full_excerpt)
        generator.return_value = f"Спасибо за обращение. {full_excerpt}"
        verified = build_l2_briefing(
            question, {}, [regulation], product="payments_transfers", draft_generator=generator
        )
        assert verified.draft.startswith(generator.return_value)
    else:
        assert "уточнить детали" in result.draft
        assert partial not in result.draft


@pytest.mark.parametrize(
    ("section", "question"),
    [
        ("Возврат комиссии только для внутренних переводов", "за внутренний перевод"),
        ("Возврат комиссии при условии перевода с дебетовой карты", "за перевод с дебетовой карты"),
        ("Возврат комиссии при переводе по СБП", "за перевод по СБП"),
    ],
)
def test_qualified_section_stays_in_the_insertable_draft_body(section: str, question: str) -> None:
    regulation = Chunk(
        section=section,
        text="Возврат комиссии занимает три рабочих дня.",
    )
    question = f"Какой срок возврата комиссии {question}?"
    expected = f"{regulation.section}. {regulation.text}"
    provider = Mock(return_value=regulation.text)
    result = build_l2_briefing(
        question, {}, [regulation], product="payments_transfers", draft_generator=provider
    )
    provider.assert_called_once()
    assert result.draft.split("\n\nСправка для сотрудника.")[0] == expected
    provider.return_value = f"Спасибо за обращение. {expected}"
    generated = build_l2_briefing(
        question, {}, [regulation], product="payments_transfers", draft_generator=provider
    )
    assert generated.draft.split("\n\nСправка для сотрудника.")[0] == provider.return_value


def test_openrouter_decisions_posts_state_and_questions(monkeypatch: pytest.MonkeyPatch) -> None:
    openrouter_env(monkeypatch)
    monkeypatch.setenv("OPENROUTER_MODEL", "openai/gpt-6-luna-decisions")
    client = OpenRouterDecisionsGenerator(OpenRouterConfig.from_env())
    opener = Mock()
    opener.open.return_value = io.BytesIO(
        json.dumps(
            {
                "answers": {
                    "is_bug": {"type": "noul", "noul": 0.96},
                    "team": {
                        "type": "choice",
                        "choice": "payments",
                        "probabilities": {"payments": 0.9, "frontend": 0.1},
                        "confidence": 0.9,
                    },
                }
            }
        ).encode("utf-8")
    )
    monkeypatch.setattr("pipeline.l2.openrouter.build_opener", lambda *_: opener)

    state = {"ticket": "Не приходит перевод"}
    questions = {
        "is_bug": {
            "type": "noul",
            "instructions": "Это дефект?",
            "criteria": {"true": "Да", "false": "Нет"},
        },
        "team": {"type": "choice", "instructions": "Команда", "criteria": {"payments": "Платежи"}},
    }
    answers = client.decide(state, questions)

    assert answers["is_bug"]["noul"] == 0.96
    args, kwargs = opener.open.call_args
    request = args[0]
    assert request.full_url == "https://openrouter.example.test/api/v1/decisions"
    assert request.get_method() == "POST"
    assert request.get_header("Authorization") == "Bearer sk-or-test-secret"
    assert kwargs["timeout"] == 7
    payload = json.loads(request.data)
    assert payload == {
        "model": "openai/gpt-6-luna-decisions",
        "state": state,
        "questions": questions,
    }


def test_openrouter_decisions_rejects_chat_completion_response(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    openrouter_env(monkeypatch)
    client = OpenRouterDecisionsGenerator(OpenRouterConfig.from_env())
    opener = Mock()
    opener.open.return_value = io.BytesIO(
        json.dumps({"choices": [{"message": {"content": "{}"}}]}).encode("utf-8")
    )
    monkeypatch.setattr("pipeline.l2.openrouter.build_opener", lambda *_: opener)

    with pytest.raises(RuntimeError, match="malformed response"):
        client.decide("state", {"q": {"type": "noul", "instructions": "?"}})


def test_openrouter_http_error_reports_status_and_redacts_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    openrouter_env(monkeypatch)
    generator = OpenRouterDraftGenerator(OpenRouterConfig.from_env())
    error = HTTPError(
        "https://openrouter.example.test/api/v1/chat/completions",
        401,
        "Unauthorized",
        {},
        io.BytesIO(
            json.dumps(
                {
                    "error": {
                        "code": "invalid_api_key",
                        "message": "No auth credentials found for sk-or-test-secret",
                    }
                }
            ).encode("utf-8")
        ),
    )
    opener = Mock()
    opener.open.side_effect = error
    monkeypatch.setattr("pipeline.l2.openrouter.build_opener", lambda *_: opener)
    context = DraftContext(
        client_text="Перевод не дошёл.",
        facts="",
        reference=None,
        regulation_excerpt=None,
    )

    with pytest.raises(RuntimeError, match=r"HTTP 401: invalid_api_key: No auth") as raised:
        generator(context)

    assert "sk-or-test-secret" not in str(raised.value)


@pytest.mark.parametrize(
    ("summary", "generation"),
    [
        ("openai/gpt-6-luna-decisions", "openai/gpt-6-luna"),
        ("openai/gpt-6-luna", "openai/gpt-6-luna-decisions"),
    ],
)
def test_model_settings_rejects_decisions_model_for_text_roles(
    monkeypatch: pytest.MonkeyPatch, summary: str, generation: str
) -> None:
    openrouter_env(monkeypatch)
    monkeypatch.setenv("SUMMARY_MODEL", summary)
    monkeypatch.setenv("GENERATION_MODELS", generation)
    monkeypatch.setenv("DECISION_MODEL", "openai/gpt-6-luna-decisions")

    with pytest.raises(ValueError, match="Decisions-модель"):
        ModelSettings.from_env()


def test_draft_generator_rejects_decisions_model_from_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    openrouter_env(monkeypatch)
    monkeypatch.setenv("OPENROUTER_MODEL", "openai/gpt-6-luna-decisions")
    monkeypatch.delenv("SUMMARY_MODEL", raising=False)

    with pytest.raises(ValueError, match="OPENROUTER_MODEL=.*Decisions-модель"):
        draft_generator_from_env()


def test_model_settings_auto_selects_decisions_api(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    openrouter_env(monkeypatch)
    monkeypatch.setenv("OPENROUTER_MODEL", "openai/base-model")
    monkeypatch.setenv("SUMMARY_MODEL", "openai/summary-model")
    monkeypatch.setenv("GENERATION_MODELS", "openai/large-model")
    monkeypatch.setenv("DECISION_MODEL", "openai/gpt-6-luna-decisions")
    monkeypatch.delenv("DECISION_MODEL_API", raising=False)

    settings = ModelSettings.from_env()

    assert settings.uses_decisions_api is True
    assert isinstance(settings.decision, OpenRouterDecisionsGenerator)
    assert settings.decision.config.model == "openai/gpt-6-luna-decisions"

    opener = Mock()
    opener.open.return_value = io.BytesIO(
        json.dumps({"data": [{"id": "openai/gpt-6-luna-decisions"}]}).encode("utf-8")
    )
    monkeypatch.setattr("pipeline.llm_queue.models.build_opener", lambda *_: opener)
    with caplog.at_level("WARNING"):
        settings.warn_if_decision_is_unusual()
    request = opener.open.call_args.args[0]
    assert request.full_url.endswith("/models?output_modalities=decisions")
    assert "не найден в каталоге" not in caplog.text
