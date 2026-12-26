from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from pipeline.agent_intake.delivery import ReplySender, SendReplyArguments
from pipeline.agent_intake.main import create_app
from pipeline.agent_intake.tickets import TicketRepository


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("AGENT_OPERATOR_TOKEN", "operator-fixture")
    with TestClient(create_app(tmp_path / "agent.sqlite3", profile="stub")) as api:
        yield api


def send(client: TestClient, text: str, client_id: str = "demo-client") -> str:
    response = client.post(
        "/v1/messages",
        json={
            "text": text,
            "channel": "email",
            "client_id": client_id,
            "attachments_meta": [{"filename": "a.pdf", "mime_type": "x", "size_bytes": 1}]
            if "вложен" in text
            else [],
            "timestamp": datetime.now(UTC).isoformat(),
        },
    )
    assert response.status_code == 201
    return response.json()["request_id"]


def queue(client: TestClient) -> dict[str, dict]:
    body = client.get(
        "/v1/operator/tickets", headers={"Authorization": "Bearer operator-fixture"}
    ).json()
    assert body["open_total"] + body["archive_total"] == len(body["tickets"])
    return {ticket["request_id"]: ticket for ticket in body["tickets"]}


def test_queue_shows_l2_and_escalated_tickets(client: TestClient) -> None:
    l2 = send(client, "Перевод по СБП не приходит.")
    fraud = send(client, "Подозреваю мошенничество: незнакомая операция.", "demo-private")

    tickets = queue(client)

    assert tickets[l2]["route"] == "l2"
    assert tickets[l2]["text"] == "Перевод по СБП не приходит."
    assert tickets[l2]["channel"] == "email"
    assert tickets[l2]["category"] == "payments_transfers"
    assert tickets[l2]["draft"]
    assert tickets[fraud]["route"] == "hitl"
    assert tickets[fraud]["escalation_reason"] == "fraud_or_security"
    assert tickets[fraud]["segment"] == "private"


def test_queue_never_exposes_unmasked_card(client: TestClient) -> None:
    request_id = send(client, "Перевод с карты 4111 1111 1111 1111 не приходит.")

    assert "4111 1111 1111 1111" not in str(queue(client)[request_id])


def test_reinstalled_application_draft_requires_operator_token(client: TestClient) -> None:
    first = client.post(
        "/v1/messages",
        json={
            "text": "Переустановил приложение. Мой email example@example.test.",
            "channel": "app_chat",
            "client_id": "demo-client",
            "attachments_meta": [],
            "timestamp": datetime.now(UTC).isoformat(),
        },
    )
    assert first.status_code == 201
    second = client.post(
        "/v1/messages",
        json={
            "text": "Приложение по-прежнему не открывается и вылетает.",
            "channel": "app_chat",
            "client_id": "demo-client",
            "thread_id": first.json()["thread_id"],
            "attachments_meta": [],
            "timestamp": datetime.now(UTC).isoformat(),
        },
    )
    assert second.status_code == 201
    accepted = second.json()
    assert accepted["decision"] == "l2"
    assert "переустанов" not in accepted["reply"]
    request_id = accepted["request_id"]
    public_ticket = client.get(f"/v1/tickets/{request_id}").json()
    assert not public_ticket["draft"]
    public_queue = client.get("/v1/operator/tickets", headers={"Authorization": "Bearer client"})
    assert all(not ticket["draft"] for ticket in public_queue.json()["tickets"])
    ticket = queue(client)[request_id]
    assert ticket["queue"] == "dbo_tech"
    assert "переустановили приложение" in ticket["draft"]
    assert "модель устройства" in ticket["draft"]
    assert "переустановил приложение" in ticket["summary"]
    assert "example.test" not in ticket["summary"]
    assert ticket["answered_at"] is None and ticket["reply"] is None


def test_l2_private_context_is_visible_only_to_the_authenticated_cabinet(
    client: TestClient,
) -> None:
    tickets = {
        send(client, f"Приложение не открывается. Имя-{number}.", f"client-{number}"): number
        for number in ("alpha", "beta")
    }
    for headers in ({}, {"Authorization": "Bearer wrong-token"}):
        anonymous_queue = client.get("/v1/operator/tickets", headers=headers)
        assert anonymous_queue.status_code == 200
        assert not tickets.keys() & {
            ticket["request_id"] for ticket in anonymous_queue.json()["tickets"]
        }
        scoped = client.get(
            "/v1/operator/tickets", params={"client_id": "client-alpha"}, headers=headers
        )
        assert scoped.status_code == 403
        for request_id in tickets:
            public = client.get(f"/v1/tickets/{request_id}", headers=headers).json()
            assert public["status"] == "open"
            assert public["queue"] == "dbo_tech"
            assert (
                public["client_id"],
                public["entities"],
                public["summary"],
                public["draft"],
            ) == ("", {}, "", "")
    authorized = queue(client)
    for request_id, number in tickets.items():
        assert authorized[request_id]["client_id"] == f"client-{number}"
        assert f"Имя-{number}" in authorized[request_id]["summary"]
        assert authorized[request_id]["draft"]
    scoped = client.get(
        "/v1/operator/tickets",
        params={"client_id": "client-alpha"},
        headers={"Authorization": "Bearer operator-fixture"},
    ).json()
    [ticket] = scoped["tickets"]
    assert ticket["client_id"] == "client-alpha"
    assert not ticket["draft"] and not ticket["summary"]


def test_reply_closes_ticket_once(client: TestClient) -> None:
    request_id = send(client, "Перевод по СБП не приходит.")
    url = f"/v1/tickets/{request_id}/reply"

    assert client.post(url, json={"text": "Проверяем перевод."}).json()["status"] == "closed"
    assert client.post(url, json={"text": "Проверяем перевод."}).status_code == 200
    assert client.post(url, json={"text": "Другой ответ"}).status_code == 409
    assert queue(client)[request_id]["reply"] == "Проверяем перевод."
    assert client.post(url, json={"text": "  "}).status_code == 422
    assert client.post(f"/v1/tickets/{uuid4()}/reply", json={"text": "а"}).status_code == 404


def test_large_queue_does_not_push_out_archive(client: TestClient) -> None:
    first, second, waiting, newest = (send(client, "Перевод по СБП не приходит.") for _ in range(4))
    for request_id in (second, first):
        client.post(f"/v1/tickets/{request_id}/reply", json={"text": "Готово"})

    assert list(queue(client)) == [newest, waiting, first, second]
    page = client.get(
        "/v1/operator/tickets?limit=1", headers={"Authorization": "Bearer operator-fixture"}
    ).json()
    assert [ticket["request_id"] for ticket in page["tickets"]] == [newest, first]
    assert (page["open_total"], page["archive_total"]) == (2, 2)
    assert page["tickets"][0]["answered_at"] is None
    assert page["tickets"][1]["answered_at"]


def test_stats_measure_answer_and_unchanged_draft(client: TestClient) -> None:
    kept, edited = (send(client, "Перевод по СБП не приходит.") for _ in range(2))
    draft = queue(client)[kept]["draft"].split("\n\nСправка для сотрудника.")[0]
    client.post(f"/v1/tickets/{kept}/reply", json={"text": draft})
    client.post(f"/v1/tickets/{edited}/reply", json={"text": "Свой текст"})

    stats = client.get("/v1/operator/stats?days=90").json()

    assert sorted(item["draft_kept"] for item in stats) == [False, True]
    assert all(item["answered_at"] and not item["open"] for item in stats)


def test_operator_can_take_over_auto_reply(client: TestClient, tmp_path: Path) -> None:
    request_id = uuid4()
    client.post(
        "/v1/tickets",
        json={"request_id": str(request_id), "client_id": "demo", "product": "accounts"},
    )
    ReplySender(tmp_path / "agent.sqlite3").send(
        SendReplyArguments(request_id=request_id, client_id="demo", chunk_id="faq-1", text="Авто")
    )
    TicketRepository(tmp_path / "agent.sqlite3").resolve(request_id)
    ticket = queue(client)[str(request_id)]
    assert (ticket["route"], ticket["reply"]) == ("auto", "Авто")
    url = f"/v1/tickets/{request_id}"
    assert client.post(f"{url}/reply", json={"text": "Поздно"}).status_code == 409

    body = {"reason": "operator_request", "priority": "high", "summary": "", "draft": ""}
    assert client.post(f"{url}/escalate", json=body).json()["status"] == "open"
    assert client.post(f"{url}/reply", json={"text": "Ответ человека"}).status_code == 200

    ticket = queue(client)[str(request_id)]
    assert (ticket["route"], ticket["status"], ticket["reply"]) == (
        "hitl",
        "closed",
        "Ответ человека",
    )
