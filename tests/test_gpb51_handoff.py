import sqlite3
from contextlib import closing
from pathlib import Path
from uuid import uuid4

from fastapi.testclient import TestClient
from pipeline.agent_intake.main import create_app
from pytest import MonkeyPatch

OPERATOR = {"Authorization": "Bearer operator-fixture"}


def test_chat_escalation_keeps_context_and_manual_queue(
    tmp_path: Path, monkeypatch: MonkeyPatch
) -> None:
    monkeypatch.setenv("AGENT_OPERATOR_TOKEN", "operator-fixture")
    db = tmp_path / "agent.sqlite3"
    request_id = str(uuid4())
    with TestClient(create_app(db)) as client:
        response = client.post(
            "/v1/channels/web_chat/messages",
            json={
                "request_id": request_id,
                "client_id": "test-client",
                "text": (
                    "У меня украли карту. Перевод не дошёл. Сумма 4 200 руб., "
                    "номер операции TX-19482. Пишите на test@example.test."
                ),
                "attachments_meta": [],
                "timestamp": "2026-12-23T12:00:00Z",
            },
        )
        assert response.status_code == 201
        message = response.json()
        assert message["decision"] == "escalated"
        assert message["ticket_queue"] == "human_review"

        url = f"/v1/tickets/{request_id}"
        ticket = client.get(url, headers=OPERATOR).json()
        assert ticket["entities"]["amounts"] == [{"amount": "4200", "currency": "RUB"}]
        assert ticket["entities"]["operation_ids"] == ["TX-19482"]
        for field in ("summary", "draft"):
            assert "TX-19482" in ticket[field]
            assert "4 200" in ticket[field]
            assert "test@example.test" not in ticket[field]

        for _ in range(2):
            routed = client.post(f"{url}/route", json={"product": "payments"}, headers=OPERATOR)
            assert routed.status_code == 200
            assert routed.json() == {**ticket, "product": "payments"}
        assert client.get(url).json()["ticket_id"] == message["ticket_id"]

    with closing(sqlite3.connect(db)) as connection:
        assert connection.execute("SELECT COUNT(*) FROM tickets").fetchone() == (1,)


def test_unescalated_ticket_can_move_to_product_queue(tmp_path: Path) -> None:
    with TestClient(create_app(tmp_path / "agent.sqlite3")) as client:
        request_id = str(uuid4())
        response = client.post(
            "/v1/tickets",
            json={"request_id": request_id, "client_id": "test-client", "product": "cards"},
        )
        assert response.status_code == 201
        routed = client.post(f"/v1/tickets/{request_id}/route", json={"product": "payments"})
        assert routed.status_code == 200
        assert routed.json()["queue"] == "payments"


def test_fraud_is_first_in_mixed_handoff_draft(tmp_path: Path, monkeypatch: MonkeyPatch) -> None:
    monkeypatch.setenv("AGENT_OPERATOR_TOKEN", "operator-fixture")
    with TestClient(create_app(tmp_path / "agent.sqlite3")) as client:
        response = client.post(
            "/v1/channels/web_chat/messages",
            json={
                "client_id": "test-client",
                "text": "У меня украли карту. Хочу досрочно погасить кредит",
                "attachments_meta": [],
                "timestamp": "2026-12-24T12:00:00Z",
            },
        )
        assert response.status_code == 201
        message = response.json()
        ticket = client.get(f"/v1/tickets/{message['request_id']}", headers=OPERATOR).json()
        assert message["decision"] == "escalated"
        assert ticket["escalation_reason"] == "fraud_or_security"
        assert "мошенничество" in ticket["draft"].splitlines()[0]
        assert "досрочно погасить кредит" in ticket["summary"]
        assert "условия кредита" not in ticket["draft"]
