import json
from decimal import Decimal
from pathlib import Path
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient
from pipeline.agent_intake.main import create_app
from pipeline.orchestrator.costs import (
    capture_external_costs,
    external_cost_details,
    record_external_token_usage,
)


@pytest.mark.parametrize(
    ("text", "decision", "diagnostic_text"),
    [
        ("Где взять выписку?", "l2", "где взять выписку"),
        ("Хочу досрочно погасить кредит", "l2", "хочу досрочно погасить кредит"),
        (
            "У меня украли карту. Зовите Тестовый Пользователь. "
            "Почта example@example.test, телефон 79161234567. Номер операции TX-19482.",
            "escalated",
            "украли карту",
        ),
    ],
)
def test_trace_keeps_only_anonymized_input(
    tmp_path: Path, text: str, decision: str, diagnostic_text: str
) -> None:
    db = tmp_path / "agent.sqlite3"
    request_id = str(uuid4())
    with TestClient(create_app(db)) as client:
        response = client.post(
            "/v1/messages",
            json={
                "request_id": request_id,
                "client_id": "private-client-value",
                "text": text,
                "channel": "web_chat",
                "attachments_meta": [],
                "timestamp": "2026-12-23T12:00:00Z",
            },
        )
        assert response.status_code == 201
        assert response.json()["decision"] == decision

    with TestClient(create_app(db)) as client:
        response = client.get(f"/v1/requests/{request_id}/trace")
        assert response.status_code == 200
        trace = response.json()["trace"]
        snapshot = trace[0]["details"]["input_snapshot"]
        assert snapshot["available"] is True
        assert snapshot["format"] == "banking_text_v1"
        assert diagnostic_text in snapshot["text"]
        for event in trace:
            assert event["details"]["cost_status"] == "no_external_calls"
            assert event["details"]["cost_scope"] == "external_calls_only"
            assert event["details"]["cost_rub"] == 0
        stored_trace = json.dumps(trace, ensure_ascii=False)
        for secret in (
            "Тестовый",
            "Пользователь",
            "example@example.test",
            "79161234567",
            "TX-19482",
            "private-client-value",
        ):
            assert secret.casefold() not in stored_trace.casefold()
        assert all("mask_map" not in event["details"] for event in trace)
        replay = client.post(
            "/v1/messages",
            json={
                "client_id": "synthetic-replay-client",
                "text": snapshot["text"],
                "channel": trace[0]["details"]["channel"],
                "attachments_meta": [],
                "timestamp": "2026-12-23T12:00:00Z",
            },
        )
        assert replay.status_code == 201
        assert replay.json()["decision"] == decision


def test_external_cost_uses_actual_usage_and_marks_missing_data() -> None:
    with capture_external_costs() as costs:
        record_external_token_usage(
            input_tokens=2000,
            output_tokens=500,
            input_rub_per_million=Decimal("1000"),
            output_rub_per_million=Decimal("3000"),
        )
        record_external_token_usage(
            input_tokens=1000,
            output_tokens=100,
            input_rub_per_million=Decimal("1000"),
            output_rub_per_million=Decimal("3000"),
        )
        assert external_cost_details(costs) == {
            "cost_rub": 4.8,
            "cost_scope": "external_calls_only",
            "cost_status": "calculated_from_usage",
            "external_call_count": 2,
            "prompt_tokens": 3000,
            "completion_tokens": 600,
        }
        record_external_token_usage(
            input_tokens=None,
            output_tokens=None,
            input_rub_per_million=Decimal("1000"),
            output_rub_per_million=Decimal("3000"),
        )
        assert external_cost_details(costs)["cost_status"] == "unknown"
        assert external_cost_details(costs)["cost_rub"] is None

    with capture_external_costs() as following:
        assert external_cost_details(following)["cost_status"] == "no_external_calls"
