import hashlib
import sqlite3
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import Mock
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from pipeline.agent_intake.main import create_app
from pipeline.agent_intake.schemas import IncomingMessage
from pipeline.agent_intake.sessions import RequestConflict
from pipeline.DataModels import Channel, ClientSegment, CRMClientContext


def test_api_queue_profile_needs_no_external_credentials(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("REDIS_URL", "redis://redis:6379")
    monkeypatch.setenv("L2_DRAFT_PROVIDER", "openrouter")
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.setattr(
        "pipeline.llm_queue.dispatcher.Dispatcher.from_url", Mock(return_value=Mock())
    )
    with TestClient(create_app(tmp_path / "api.db")) as client:
        assert client.get("/readyz").status_code == 200


def test_legacy_trusted_retry_and_live_batch_conflict(tmp_path: Path):
    path = tmp_path / "api.db"
    app = create_app(path)
    with TestClient(app):
        service = app.state.intake_service
        msg = IncomingMessage(
            request_id=uuid4(),
            client_id="test",
            channel=Channel.WEB_CHAT,
            timestamp=datetime.now(UTC),
            attachments_meta=[],
            text="Как получить выписку?",
        )
        profile = CRMClientContext(client_id="test", client_segment=ClientSegment.MASS)
        legacy = hashlib.sha256(
            (msg.model_dump_json() + "\n" + profile.model_dump_json()).encode()
        ).hexdigest()
        first = service.accept(msg, inline=True, batch_profile=profile)
        with closing(sqlite3.connect(path)) as db:
            assert db.execute("SELECT fingerprint FROM intake_sessions").fetchone() == (legacy,)
        assert first.ticket_id == service.accept(msg, inline=True, batch_profile=profile).ticket_id
        live = msg.model_copy(update={"request_id": uuid4()})
        service.accept(live)
        with pytest.raises(RequestConflict):
            service.accept(live, inline=True)


def test_vip_gate_precedes_local_financial_action(tmp_path: Path):
    app = create_app(tmp_path / "api.db")
    with TestClient(app):
        msg = IncomingMessage(
            request_id=uuid4(),
            client_id="test",
            channel=Channel.WEB_CHAT,
            timestamp=datetime.now(UTC),
            attachments_meta=[],
            text="Разблокируйте мою карту",
        )
        profile = CRMClientContext(client_id="test", client_segment=ClientSegment.PRIVATE)
        state = app.state.intake_service.accept(msg, inline=True, batch_profile=profile)
        diagnostic = state.trace[-1].details["faq_diagnostic"]
        assert diagnostic["first_blocking_gate"] == "vip_segment"
        assert "financial_action" in diagnostic["all_blocking_flags"]
