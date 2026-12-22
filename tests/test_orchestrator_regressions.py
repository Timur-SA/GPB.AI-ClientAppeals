import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any, cast
from uuid import UUID, uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pipeline.agent_intake.main import create_app


@pytest.fixture
def client(tmp_path: Path) -> Iterator[TestClient]:
    with TestClient(create_app(tmp_path / "agent.sqlite3")) as test_client:
        yield test_client


def message(text: str = "Где взять выписку?") -> dict[str, Any]:
    return {
        "text": text,
        "channel": "web_chat",
        "client_id": "test-client",
        "attachments_meta": [],
        "timestamp": "2026-12-11T12:00:00+03:00",
    }


def unavailable_thread(client: TestClient, foreign: bool) -> str:
    if not foreign:
        return str(uuid4())
    response = client.post("/v1/messages", json={**message(), "client_id": "other-client"})
    assert response.status_code == 201
    return response.json()["thread_id"]


@pytest.mark.parametrize("endpoint", ["/v1/messages", "/v1/channels/web_chat/messages"])
@pytest.mark.parametrize("foreign", [False, True], ids=["unknown", "foreign"])
def test_unavailable_thread_returns_404(client: TestClient, endpoint: str, foreign: bool) -> None:
    payload = {**message(), "thread_id": unavailable_thread(client, foreign)}
    if endpoint != "/v1/messages":
        payload.pop("channel")

    response = client.post(endpoint, json=payload)

    assert response.status_code == 404
    assert response.json() == {"detail": "Thread not found"}


@pytest.mark.parametrize("foreign", [False, True], ids=["unknown", "foreign"])
def test_batch_continues_after_unavailable_thread(client: TestClient, foreign: bool) -> None:
    invalid = {**message(), "thread_id": unavailable_thread(client, foreign)}

    response = client.post(
        "/v1/batch",
        json={"format": "jsonl", "content": "\n".join(map(json.dumps, [invalid, message()]))},
    )

    assert response.status_code == 200
    body = response.json()
    assert (body["total"], body["accepted"], body["rejected"]) == (2, 1, 1)
    assert body["items"][0]["status"] == "rejected"
    assert body["items"][0]["error"] == "Thread not found"
    accepted = body["items"][1]
    assert accepted["status"] == "accepted"
    assert client.get(f"/v1/requests/{accepted['request_id']}/trace").status_code == 200


@pytest.mark.parametrize(
    ("text", "decision", "product"),
    [
        ("Хочу досрочно погасить кредит", "l2", "loans"),
        ("Где взять выписку?", "auto", "accounts"),
        ("Где посмотреть перевод?", "auto", "payments"),
        ("Где посмотреть вклад?", "auto", "deposits"),
    ],
)
def test_ticket_uses_canonical_product_queue(
    client: TestClient, text: str, decision: str, product: str
) -> None:
    response = client.post("/v1/messages", json=message(text))

    assert response.status_code == 201
    accepted = response.json()
    assert accepted["decision"] == decision
    ticket = client.get(f"/v1/tickets/{accepted['request_id']}")
    assert ticket.status_code == 200
    assert ticket.json()["product"] == product
    assert ticket.json()["queue"] == product
    trace = client.get(f"/v1/requests/{accepted['request_id']}/trace").json()
    assert trace["trace"][-1]["details"]["queue"] == product


@pytest.mark.parametrize(
    ("text", "method", "failed_node"),
    [
        ("Где взять выписку?", "create", "auto"),
        ("Хочу досрочно погасить кредит", "create", "l2"),
        ("Хочу досрочно погасить кредит", "route", "l2"),
    ],
)
def test_terminal_failure_persists_successful_fallback(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, text: str, method: str, failed_node: str
) -> None:
    repository = cast(FastAPI, client.app).state.ticket_repository
    original = getattr(repository, method)
    calls = 0

    def fail_once(*args: Any, **kwargs: Any) -> Any:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("temporary ticket failure")
        return original(*args, **kwargs)

    monkeypatch.setattr(repository, method, fail_once)

    response = client.post("/v1/messages", json=message(text))

    assert response.status_code == 201
    accepted = response.json()
    assert accepted["decision"] == "escalated"
    assert accepted["reasons"] == ["system_fallback"]
    if method == "create":
        assert calls == 2
    ticket = client.get(f"/v1/tickets/{accepted['request_id']}").json()
    assert ticket["queue"] == "human_review"
    assert ticket["escalation_reason"] == "system_fallback"
    stored = cast(FastAPI, client.app).state.intake_service.history.get_l2_message(
        "test-client", UUID(accepted["thread_id"]), accepted["request_id"]
    )
    assert stored is not None
    assert stored.decision == "escalated"
    assert stored.reasons == ["system_fallback"]
    response = client.get(f"/v1/requests/{accepted['request_id']}/trace")
    assert response.status_code == 200
    trace = response.json()
    assert trace["decision"] == stored.decision
    assert trace["reasons"] == stored.reasons
    assert [event["node"] for event in trace["trace"]] == [
        "intake",
        "crm",
        "safety",
        "classification",
        failed_node,
        "escalated",
    ]
    failed = trace["trace"][-2]
    assert failed["status"] == "error"
    assert failed["edge"] == "escalated"
    assert trace["trace"][-1]["status"] == "ok"


def test_failed_node_duration_uses_milliseconds(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    def unavailable(*_: Any) -> None:
        raise RuntimeError("classifier unavailable")

    ticks = iter([0.0, 0.1] * 5)
    monkeypatch.setattr("pipeline.orchestrator.engine.perf_counter", lambda: next(ticks))
    monkeypatch.setattr(
        "pipeline.orchestrator.classification.KeywordClassifier.classify", unavailable
    )

    response = client.post("/v1/messages", json=message())

    assert response.status_code == 201
    request_id = response.json()["request_id"]
    trace = client.get(f"/v1/requests/{request_id}/trace").json()["trace"]
    failed = next(event for event in trace if event["status"] == "error")
    assert failed["node"] == "classification"
    assert failed["duration_ms"] == 100.0
    assert all(event["duration_ms"] == 100.0 for event in trace)


@pytest.mark.parametrize(
    ("text", "reason", "rule"),
    [
        ("Я потеряла карту", "fraud_or_security", "fraud_or_security"),
        ("Карта украдена", "fraud_or_security", "fraud_or_security"),
        ("Хочу заблокировать карту", "financial_action", "financial_action"),
        ("Погасите мой кредит", "financial_action", "financial_action"),
        ("Сколько я получу со своего вклада", "financial_action", "financial_action"),
        ("Прошу погасить задолженность", "financial_action", "financial_action"),
        ("Условия вклада на 150 000 рублей", "vip_or_large_amount", "large_amount"),
        ("Условия вклада на 150 тыс. рублей", "vip_or_large_amount", "large_amount"),
        ("Условия вклада на 150 000,00 руб.", "vip_or_large_amount", "large_amount"),
        ("Условия вклада на 100 000,01 ₽", "vip_or_large_amount", "large_amount"),
    ],
)
def test_fix02_financial_risks_in_api_trace(
    client: TestClient, text: str, reason: str, rule: str
) -> None:
    response = client.post("/v1/messages", json=message(text))
    assert response.status_code == 201
    payload = response.json()
    assert payload["decision"] == "escalated"
    assert reason in payload["reasons"]
    trace = client.get(f"/v1/requests/{payload['request_id']}/trace").json()["trace"]
    assert trace[-1]["details"]["routing_rule"] == rule
    assert all(event["node"] not in {"retrieval", "auto"} for event in trace)


@pytest.mark.parametrize(
    ("attachment_text", "expected_reason", "rule"),
    [
        ("Закройте вклад", "financial_action", "financial_action"),
        ("150 000 рублей", "vip_or_large_amount", "large_amount"),
        ("150 тыс. рублей", "vip_or_large_amount", "large_amount"),
        ("Карта украдена", "fraud_or_security", "fraud_or_security"),
        ("Подам в суд", "complaint_or_legal", "complaint_or_legal"),
        ("Посоветуйте, стоит ли закрыть депозит", "out_of_domain", "personal_advice"),
        ("Сколько я получу со своего вклада", "financial_action", "financial_action"),
    ],
)
def test_fix02_financial_risks_in_readable_attachments(
    client: TestClient, attachment_text: str, expected_reason: str, rule: str
) -> None:
    attachments = [
        {
            "filename": "note.txt",
            "mime_type": "text/plain",
            "size_bytes": 64,
            "has_extracted_text": True,
            "extracted_text": "Выписка по карте",
        },
        {
            "filename": "request.txt",
            "mime_type": "text/plain",
            "size_bytes": 64,
            "has_extracted_text": True,
            "extracted_text": attachment_text,
        },
    ]
    response = client.post(
        "/v1/messages", json={**message("Выписка по карте"), "attachments_meta": attachments}
    )
    assert response.status_code == 201
    payload = response.json()
    assert payload["decision"] == "escalated"
    assert expected_reason in payload["reasons"]
    trace = client.get(f"/v1/requests/{payload['request_id']}/trace").json()["trace"]
    assert trace[-1]["details"]["routing_rule"] == rule
    assert all(event["node"] not in {"retrieval", "auto"} for event in trace)


@pytest.mark.parametrize(
    ("text", "attachment", "reason"),
    [
        ("Закройте", "мой вклад", "financial_action"),
        ("Закройте\n", "\nмой вклад", "financial_action"),
        ("Я потеряла", "свою карту", "fraud_or_security"),
    ],
)
def test_risks_across_message_and_attachment(client, text, attachment, reason):
    response = client.post(
        "/v1/messages",
        json={
            **message(text),
            "attachments_meta": [
                {
                    "filename": "detail.txt",
                    "mime_type": "text/plain",
                    "size_bytes": 64,
                    "has_extracted_text": True,
                    "extracted_text": attachment,
                }
            ],
        },
    )
    assert response.status_code == 201
    assert response.json()["decision"] == "escalated"
    assert reason in response.json()["reasons"]


def test_separate_amount_fragments_are_not_concatenated(client):
    response = client.post(
        "/v1/messages",
        json={
            **message("Условия вклада на 100"),
            "attachments_meta": [
                {
                    "filename": "number.txt",
                    "mime_type": "text/plain",
                    "size_bytes": 64,
                    "has_extracted_text": True,
                    "extracted_text": "000 рублей",
                }
            ],
        },
    )
    assert response.status_code == 201
    assert "vip_or_large_amount" not in response.json()["reasons"]
