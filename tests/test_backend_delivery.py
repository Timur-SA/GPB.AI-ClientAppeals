import csv
import io
import json
import sqlite3
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path
from statistics import median
from textwrap import dedent
from time import perf_counter
from unittest.mock import patch
from uuid import UUID, uuid4

import pytest
from fastapi.testclient import TestClient
from pipeline.agent_intake import batch, service
from pipeline.agent_intake.history import L2Message, SQLiteHistory
from pipeline.agent_intake.main import create_app
from pipeline.agent_intake.schemas import IncomingMessage
from pipeline.agent_intake.sessions import Checkpoint
from pipeline.agent_intake.tickets import TicketCreate, TicketRepository
from pipeline.DataModels import (
    AgentState,
    Channel,
    Classification,
    Complexity,
    HistoryMessage,
    Priority,
    Stage,
)
from pipeline.retrieval.chunks import Chunk, SearchResult
from pydantic import Field


def message(**fields):
    return {
        "request_id": str(uuid4()),
        "client_id": "test-client",
        "text": "Где взять выписку?",
        "channel": "web_chat",
        "attachments_meta": [],
        "timestamp": "2026-12-14T12:00:00Z",
        **fields,
    }


def test_channel_reply_history_feedback_and_deduplication(tmp_path: Path) -> None:
    db = tmp_path / "agent.sqlite3"
    with TestClient(create_app(db)) as client:
        for channel in Channel:
            payload = message(channel=channel.value)
            endpoint = f"/v1/channels/{channel.value}/messages"
            response = client.post(endpoint, json=payload)
            assert response.status_code == 201
            body = response.json()
            assert body["channel"] == channel.value
            assert body["reply"]
            assert client.post(endpoint, json=payload).json() == body
            assert (
                client.post(endpoint, json={**payload, "text": "Где перевод?"}).status_code == 409
            )
            assert (
                client.get(f"/v1/tickets/{body['request_id']}").json()["ticket_id"]
                == body["ticket_id"]
            )

        request_id = body["request_id"]
        thread_id = body["thread_id"]
        following = message(channel=channel.value, thread_id=thread_id)
        assert client.post(endpoint, json=following).json()["thread_id"] == thread_id
        feedback = f"/v1/requests/{request_id}/feedback"
        assert (
            client.put(feedback, json={"client_id": "another-client", "rating": 5}).status_code
            == 404
        )
        for rating in (3, 5, 5):
            response = client.put(feedback, json={"client_id": "test-client", "rating": rating})
            assert response.json() == {
                "request_id": request_id,
                "thread_id": thread_id,
                "rating": rating,
            }

    with closing(sqlite3.connect(db)) as con:
        assert con.execute("SELECT rating FROM message_feedback").fetchall() == [(5,)]
        assert con.execute("SELECT count(*) FROM tickets").fetchone() == (len(Channel) + 1,)


def test_dataset_batch_and_trace(tmp_path: Path) -> None:
    source = (
        "request_id,channel,created_at,client_id,text,category,operator_reply\n"
        "REQ-XYZ,web_chat,2026-05-05T07:10:00,test-client,Где взять выписку?,fraud_security,ignore\n"
    )
    with TestClient(create_app(tmp_path / "agent.sqlite3")) as client:
        csv_request = {"format": "csv", "content": source}
        response = client.post("/v1/batch", json=csv_request)
        item = response.json()["items"][0]
        assert item["status"] == "accepted"
        assert item["request_id"] == "REQ-XYZ"
        assert item["category"] == "account_info"
        assert item["subcategory"] == "balance_statement"
        assert item["complexity"] == "simple"
        assert item["priority"] == "normal"
        assert item["reply"] and item["escalation_reason"] is None
        assert client.post("/v1/batch", json=csv_request).json() == response.json()

        rows = [
            message(text="Хочу досрочно погасить кредит"),
            message(text="Моя почта demo@example.test. У меня украли карту."),
        ]
        response = client.post(
            "/v1/batch", json={"format": "jsonl", "content": "\n".join(map(json.dumps, rows))}
        )
        items = response.json()["items"]
        assert [row["decision"] for row in items] == ["l2", "escalated"]
        assert items[1]["escalation_reason"]
        for key in [item["internal_request_id"], *(row["internal_request_id"] for row in items)]:
            trace = client.get(f"/v1/requests/{key}/trace").json()
            assert trace["trace"][0]["details"]["channel"] == "web_chat"
            assert trace["trace"][-1]["details"]["tool_calls"]
            assert all(event["details"]["cost_rub"] == 0 for event in trace["trace"])
            assert "demo@example.test" not in json.dumps(trace)


@pytest.mark.parametrize("file_format", ["csv", "jsonl"])
def test_batch_replays_only_matching_historical_long_row(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, file_format: str
) -> None:
    class LegacyMessage(IncomingMessage):
        text: str = Field(repr=False)

    def batch_payload(row: dict) -> dict[str, str]:
        if file_format == "jsonl":
            return {"format": "jsonl", "content": json.dumps(row)}
        data = {**row, "attachments_meta": json.dumps(row["attachments_meta"])}
        data["created_at"] = data.pop("timestamp")
        stream = io.StringIO(newline="")
        writer = csv.DictWriter(stream, fieldnames=list(data))
        writer.writeheader()
        writer.writerow(data)
        return {"format": "csv", "content": stream.getvalue()}

    database = tmp_path / "intake.sqlite3"
    original_id = "REQ-LEGACY" if file_format == "csv" else str(uuid4())
    new_id = "REQ-NEW" if file_format == "csv" else str(uuid4())
    original = message(request_id=original_id, text="а" * 10_001)
    profiles = tmp_path / "profiles.csv"
    profiles.write_text(
        "request_id,client_id,client_segment,active_products,tenure_months\n"
        f"{original_id},test-client,premium,cards,12\n"
        f"{original_id},another-client,premium,cards,12\n"
        f"{new_id},test-client,premium,cards,12\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("AGENT_BATCH_PROFILE_CSV", str(profiles))
    with (
        patch.object(batch, "IncomingMessage", LegacyMessage),
        patch.object(service, "MAX_MESSAGE_LENGTH", 10_001),
        TestClient(create_app(database)) as old_client,
    ):
        accepted = old_client.post("/v1/batch", json=batch_payload(original))
        assert accepted.status_code == 200 and accepted.json()["accepted"] == 1

    app = create_app(database)
    with (
        TestClient(app) as client,
        patch.object(type(app.state.intake_service.graph), "run", side_effect=AssertionError),
    ):
        repeated = client.post("/v1/batch", json=batch_payload(original))
        assert repeated.status_code == 200 and repeated.json() == accepted.json()

        for change in (
            {"request_id": new_id},
            {"request_id": None},
            {"client_id": "another-client"},
            {"text": "б" + original["text"][1:]},
        ):
            rejected = client.post("/v1/batch", json=batch_payload({**original, **change}))
            assert rejected.status_code == 200 and rejected.json()["rejected"] == 1
            item = rejected.json()["items"][0]
            assert item["error"] == "Invalid fields: text"
            assert item["internal_request_id"] is None

    with closing(sqlite3.connect(database)) as connection:
        assert connection.execute("SELECT COUNT(*) FROM intake_sessions").fetchone() == (1,)
        assert connection.execute("SELECT COUNT(*) FROM messages").fetchone() == (1,)


def test_existing_message_without_session_is_preserved(tmp_path: Path) -> None:
    db = tmp_path / "agent.sqlite3"
    payload = message()
    history = SQLiteHistory(db)
    history.initialize()
    previous = HistoryMessage(
        request_id=payload["request_id"],
        timestamp=datetime(2026, 12, 14, tzinfo=UTC),
        text_model="Исходное обращение",
    )
    thread_id, _ = history.append(payload["client_id"], None, previous)

    with TestClient(create_app(db)) as client:
        response = client.post("/v1/messages", json={**payload, "thread_id": str(thread_id)})
    assert response.status_code == 409
    with closing(sqlite3.connect(db)) as con:
        assert con.execute("SELECT text_model, text_l2 FROM messages").fetchall() == [
            (previous.text_model, None),
        ]
        assert con.execute("SELECT count(*) FROM intake_sessions").fetchone() == (0,)
        assert con.execute("SELECT count(*) FROM tickets").fetchone() == (0,)


def test_existing_ticket_is_bound_to_its_client(tmp_path: Path) -> None:
    db = tmp_path / "agent.sqlite3"
    payload = message()
    repository = TicketRepository(db)
    repository.initialize()
    existing, _ = repository.create(
        TicketCreate(
            request_id=UUID(payload["request_id"]),
            client_id="ticket-owner",
            product="test-product",
            summary="Первоначальный тикет",
        )
    )

    with TestClient(create_app(db)) as client:
        assert client.post("/v1/messages", json=payload).status_code == 409
        with closing(sqlite3.connect(db)) as con:
            assert con.execute("SELECT count(*) FROM messages").fetchone() == (0,)
            assert con.execute("SELECT count(*) FROM intake_sessions").fetchone() == (0,)
        assert repository.get(existing.request_id) == existing

        matching_owner = {**payload, "client_id": existing.client_id}
        assert client.post("/v1/messages", json=matching_owner).status_code == 201
        assert repository.get(existing.request_id).ticket_id == existing.ticket_id


def test_dataset_ids_distinguish_client_and_request_parts(tmp_path: Path) -> None:
    rows = [
        message(client_id="sample:office", request_id="1"),
        message(client_id="sample", request_id="office:1"),
    ]
    batch = {"format": "jsonl", "content": "\n".join(map(json.dumps, rows))}
    with TestClient(create_app(tmp_path / "agent.sqlite3")) as client:
        result = client.post("/v1/batch", json=batch).json()
        assert result["accepted"] == 2
        assert len({item["internal_request_id"] for item in result["items"]}) == 2
        assert client.post("/v1/batch", json=batch).json() == result


@pytest.mark.parametrize("stop_before", ["crm", None], ids=["after-intake", "after-ticket"])
def test_resume_after_worker_restart(tmp_path: Path, stop_before: str | None) -> None:
    db = tmp_path / "agent.sqlite3"
    payload = message()
    run_worker = dedent(
        """
        import json
        import os
        import sys
        from pathlib import Path

        sys.path.insert(0, str(Path.cwd()))
        from fastapi.testclient import TestClient
        from pipeline.agent_intake.main import create_app
        from pipeline.agent_intake.sessions import Sessions

        save = Sessions.save
        stop_before = json.loads(sys.argv[3])

        def interrupt(self, state, next_stage):
            save(self, state, next_stage)
            if next_stage == stop_before:
                os._exit(42)

        Sessions.save = interrupt
        with TestClient(create_app(Path(sys.argv[1]))) as client:
            client.post("/v1/messages", json=json.loads(sys.argv[2]))
        """
    )
    exited = subprocess.run(
        [sys.executable, "-c", run_worker, str(db), json.dumps(payload), json.dumps(stop_before)],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
        timeout=25,
        check=False,
    )
    assert exited.returncode == 42, exited.stderr

    with TestClient(create_app(db)) as restarted:
        response = restarted.post("/v1/messages", json=payload)
        assert response.status_code == 201
        assert restarted.post("/v1/messages", json=payload).json() == response.json()
        trace = restarted.get(f"/v1/requests/{payload['request_id']}/trace").json()
        assert sum(event["node"] == "intake" for event in trace["trace"]) == 1

    with closing(sqlite3.connect(db)) as con:
        assert con.execute("SELECT count(*) FROM messages").fetchone() == (1,)
        assert con.execute("SELECT count(*) FROM tickets").fetchone() == (1,)
        data = con.execute("SELECT checkpoint FROM intake_sessions").fetchone()[0]
        assert payload["text"] not in data
        assert payload["client_id"] not in data


def test_checkpoint_persists_grounding_and_clarification(tmp_path: Path) -> None:
    chunk = Chunk(
        chunk_id="cards-1",
        product="cards",
        version="1.0",
        date="2026-01-01",
        section="Лимиты",
        source_url="https://example.org/cards-1",
        text="Дневной лимит снятия наличных — 100 000 ₽.",
    )
    state = AgentState(
        request_id=str(uuid4()),
        thread_id=uuid4(),
        channel=Channel.WEB_CHAT,
        client_id="test-client",
        attachments_meta=[],
        timestamp=datetime(2026, 12, 18, tzinfo=UTC),
        history=[],
        text_raw="Какой лимит по карте?",
        text_model="Какой лимит по карте?",
        mask_map={},
        classification=Classification(
            category="cards",
            subcategory="limits",
            complexity=Complexity.SIMPLE,
            priority=Priority.NORMAL,
            confidence=0.9,
        ),
        resolved_question="Какой лимит по карте?",
        grounding="clarify",
        clarification="Уточните, пожалуйста, о каком лимите речь?",
        evidence_excerpt=chunk.text,
        retrieved_chunks=[SearchResult(chunk=chunk, score=1.0, bm25_score=0.5, dense_score=0.5)],
        decision="clarify",
        reasons=[],
        stage=Stage.CLARIFY,
    )
    checkpoint = Checkpoint.capture(state, None)
    restored = Checkpoint.model_validate_json(checkpoint.model_dump_json())
    assert restored.resolved_question == state.resolved_question
    assert restored.grounding == "clarify"
    assert restored.clarification == state.clarification
    assert restored.evidence_excerpt == chunk.text
    assert [item.chunk.chunk_id for item in restored.retrieved_chunks] == ["cards-1"]


def test_history_restore_marks_awaiting_clarification(tmp_path: Path) -> None:
    db = tmp_path / "agent.sqlite3"
    history = SQLiteHistory(db)
    history.initialize()
    first = HistoryMessage(
        request_id=str(uuid4()),
        timestamp=datetime(2026, 12, 18, tzinfo=UTC),
        text_model="Какой лимит по карте?",
    )
    thread_id, _ = history.append(
        "test-client",
        None,
        first,
        l2_message=L2Message(
            text_l2=first.text_model,
            mask_map={},
            decision="clarify",
            reasons=["clarification_required"],
        ),
    )
    second = HistoryMessage(
        request_id=str(uuid4()),
        timestamp=datetime(2026, 12, 18, 0, 5, tzinfo=UTC),
        text_model="На покупки",
    )
    history.append("test-client", thread_id, second)
    history.update_l2(
        second.request_id,
        L2Message(
            text_l2=second.text_model, mask_map={}, decision="auto", reasons=["request_validated"]
        ),
    )
    text, restored_history, stored = history.restore("test-client", thread_id, second.request_id)
    assert text == second.text_model
    assert [item.request_id for item in restored_history] == [first.request_id]
    assert restored_history[0].awaiting_clarification is True
    assert stored.decision == "auto"


def test_fifty_concurrent_sessions_and_retries(tmp_path: Path) -> None:
    db = tmp_path / "agent.sqlite3"
    payloads = [message(client_id=f"test-{index}") for index in range(50)]

    with TestClient(create_app(db)) as client, ThreadPoolExecutor(max_workers=50) as pool:

        def send(payload):
            start = perf_counter()
            response = client.post("/v1/messages", json=payload)
            return response.status_code, response.json(), (perf_counter() - start) * 1000

        first = list(pool.map(send, payloads))
        retries = list(pool.map(send, payloads + payloads[:10]))

    durations = sorted(result[2] for result in first)
    errors = sum(status != 201 for status, _, _ in first + retries)
    with closing(sqlite3.connect(db)) as con:
        ticket_count = con.execute("SELECT count(*) FROM tickets").fetchone()[0]
        duplicate_count = con.execute(
            "SELECT count(*) FROM (SELECT request_id FROM tickets GROUP BY request_id HAVING count(*) > 1)"
        ).fetchone()[0]
    print(
        f"sessions={len(first)} p50_ms={median(durations):.1f} p95_ms={durations[47]:.1f} "
        f"errors={errors} duplicate_tickets={duplicate_count}"
    )
    assert errors == duplicate_count == 0
    assert ticket_count == len(first)
    assert [body for _, body, _ in retries] == [body for _, body, _ in first + first[:10]]
