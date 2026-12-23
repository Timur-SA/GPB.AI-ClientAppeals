from pathlib import Path
from typing import NoReturn

from pipeline.agent_intake.crm import MockCRM
from pipeline.agent_intake.history import SQLiteHistory
from pipeline.agent_intake.schemas import IncomingMessage
from pipeline.agent_intake.service import IntakeService


def incoming_message(text: str = "Где взять выписку?") -> IncomingMessage:
    return IncomingMessage(
        text=text,
        client_id="test-client",
        channel="web_chat",
        attachments_meta=[],
        timestamp="2026-12-10T12:00:00+03:00",
    )


def test_crm_timeout_is_marked_in_reasons_and_state(tmp_path: Path) -> None:
    history = SQLiteHistory(tmp_path / "intake.sqlite3")
    history.initialize()

    def unavailable(_: str) -> NoReturn:
        raise TimeoutError("CRM is unavailable")

    service = IntakeService(
        history,
        MockCRM(fetcher=unavailable, sleep=lambda _: None),
    )

    state = service.accept(incoming_message())

    assert state.decision == "escalated"
    assert state.crm_degraded is True
    assert state.crm_context is not None
    assert state.crm_context.is_enriched is False
    assert state.reasons == ["system_fallback", "crm_degraded"]

    assert state.thread_id is not None
    stored = history.get_l2_message(state.client_id, state.thread_id, state.request_id)
    assert stored is not None
    assert stored.reasons == ["system_fallback", "crm_degraded"]


def test_enriched_crm_context_does_not_add_degradation_reason(tmp_path: Path) -> None:
    history = SQLiteHistory(tmp_path / "intake.sqlite3")
    history.initialize()
    service = IntakeService(history, MockCRM())

    state = service.accept(incoming_message())

    assert state.crm_degraded is False
    assert state.crm_context is not None
    assert state.crm_context.is_enriched is True
    assert state.reasons == ["request_validated"]
