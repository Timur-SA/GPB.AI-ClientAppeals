import sqlite3
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import Mock, patch
from uuid import UUID, uuid4

import numpy as np
import pytest
from fastapi.testclient import TestClient
from pipeline.agent_intake.crm import MockCRM
from pipeline.agent_intake.history import SQLiteHistory
from pipeline.agent_intake.main import create_app
from pipeline.agent_intake.tickets import TicketRepository
from pipeline.DataModels import (
    AgentState,
    Channel,
    Classification,
    Complexity,
    Priority,
    Sentiment,
    Stage,
)
from pipeline.l2.briefing import build_l2_briefing
from pipeline.orchestrator.build import build_graph
from pipeline.orchestrator.finalize import InconsistentState, assert_consistent
from pipeline.retrieval.chunks import DEFAULT_SOURCE, Chunk, SearchResult, load_chunks


def faq_chunk(chunk_id: str = "faq-v1.0-2-1") -> Chunk:
    return next(chunk for chunk in load_chunks(DEFAULT_SOURCE) if chunk.chunk_id == chunk_id)


def message(text: str) -> dict[str, object]:
    return {
        "text": text,
        "channel": "web_chat",
        "client_id": "test-client",
        "attachments_meta": [],
        "timestamp": "2026-12-21T12:00:00+03:00",
    }


def app_with_faq(tmp_path: Path):
    chunk = faq_chunk()
    search = Mock()
    search.search_with_vector.return_value = (
        [SearchResult(chunk=chunk, score=1, bm25_score=1, dense_score=1)],
        np.array([1.0]),
    )
    search.encoder.identity = "contract-test"
    reranker = Mock()
    reranker.score.return_value = [1.0]
    admission = Mock(threshold=0.5)
    admission.score.return_value = 1.0
    classifier = Mock()
    classifier.classify.return_value = Classification(
        category="payments_transfers",
        subcategory="sbp_limit",
        complexity=Complexity.SIMPLE,
        priority=Priority.NORMAL,
        sentiment=Sentiment.NEUTRAL,
        confidence=0.95,
        source="sklearn",
    )
    with patch(
        "pipeline.agent_intake.main.build_graph",
        side_effect=lambda **kwargs: build_graph(
            **dict(
                kwargs,
                classifier=classifier,
                retrieval=search,
                reranker=reranker,
                answerability=admission,
            )
        ),
    ):
        return create_app(tmp_path / "agent.sqlite3", allow_demo_auto=True)


def test_auto_sends_verified_faq_and_marks_ticket_auto_resolved(tmp_path: Path) -> None:
    with TestClient(app_with_faq(tmp_path)) as client:
        response = client.post(
            "/v1/messages", json=message("Какая комиссия взимается в рамках лимита СБП?")
        )
        assert response.status_code == 201
        data = response.json()
        assert data["decision"] == "auto"
        assert "дата 2026-06-01" in data["reply"]
        ticket = client.get(f"/v1/tickets/{data['request_id']}").json()
        assert ticket["status"] == "auto-resolved"
        trace = client.get(f"/v1/requests/{data['request_id']}/trace").json()["trace"]
    auto = trace[-1]
    assert auto["node"] == "auto"
    assert auto["is_stub"] is False
    assert auto["details"]["reply_generated"] is True
    assert auto["details"]["reply_sent"] is True
    assert auto["details"]["ticket_status"] == "auto-resolved"
    names = [call["name"] for call in auto["details"]["tool_calls"]]
    assert names == ["create_ticket", "send_reply"]
    assert all(call["status"] == "ok" for call in auto["details"]["tool_calls"])


def test_batch_exposes_confirmed_auto_delivery(tmp_path):
    import json

    with TestClient(app_with_faq(tmp_path)) as client:
        payload = message("Какая комиссия взимается в рамках лимита СБП?")
        payload["created_at"] = payload.pop("timestamp")
        payload["request_id"] = "REQ-100001"
        response = client.post(
            "/v1/batch", json={"format": "jsonl", "content": json.dumps(payload)}
        )
        item = response.json()["items"][0]
        assert (item["decision"], item["delivery_status"], item["ticket_status"]) == (
            "auto",
            "sent",
            "auto-resolved",
        )
        key = item["internal_request_id"]
        client.post(
            f"/v1/tickets/{key}/escalate",
            json={"reason": "operator_request", "priority": "high", "summary": "", "draft": ""},
        ).raise_for_status()
        repeated = client.post(
            "/v1/batch", json={"format": "jsonl", "content": json.dumps(payload)}
        ).json()["items"][0]
        current = client.get(f"/v1/requests/{key}/outcome").json()
        for field in ("decision", "delivery_status", "ticket_status"):
            assert repeated[field] == current[field]
        assert repeated["decision"] == "escalated" and repeated["ticket_status"] == "open"
        assert repeated["reply"] != item["reply"]
        assert repeated["escalation_reason"] == "manual_escalation"
        assert client.get(f"/v1/requests/{key}/trace").json()["decision"] == "auto"
        with closing(sqlite3.connect(tmp_path / "agent.sqlite3")) as db:
            assert db.execute("SELECT count(*) FROM sent_replies").fetchone() == (1,)


def test_auto_requires_verified_answer_and_sent_reply() -> None:
    state = AgentState(
        request_id=str(uuid4()),
        thread_id=uuid4(),
        channel=Channel.WEB_CHAT,
        client_id="test-client",
        attachments_meta=[],
        timestamp=datetime(2026, 12, 21, tzinfo=UTC),
        history=[],
        text_raw="??",
        text_model="??",
        mask_map={},
        classification=Classification(
            category="payments_transfers",
            subcategory="sbp_limit",
            complexity=Complexity.SIMPLE,
            priority=Priority.NORMAL,
            confidence=0.95,
        ),
        grounding="supported",
        evidence_excerpt=faq_chunk().text,
        retrieved_chunks=[SearchResult(chunk=faq_chunk(), score=1, bm25_score=1, dense_score=1)],
        decision="auto",
        reasons=["request_validated"],
        stage=Stage.AUTO,
    )
    with pytest.raises(InconsistentState, match="no verified answer"):
        assert_consistent(state)


def test_l2_draft_uses_reviewed_faq_answer_text() -> None:
    chunk = faq_chunk("faq-v1.0-4-2")
    result = build_l2_briefing("Хочу досрочно погасить кредит", {}, [chunk])
    assert result.reference is not None
    assert "досрочн" in result.draft
    assert chunk.text.split("\n\n", 2)[2] in result.draft


def test_escalated_ticket_has_high_priority_and_factual_summary(tmp_path: Path) -> None:
    class LowPriorityClassifier:
        def classify(self, text, context):
            return Classification(
                category="payments_transfers",
                subcategory="transfer_failed",
                complexity=Complexity.SIMPLE,
                priority=Priority.LOW,
                sentiment=Sentiment.NEGATIVE,
                confidence=0.99,
            )

    path = tmp_path / "agent.sqlite3"
    history = SQLiteHistory(path)
    history.initialize()
    tickets = TicketRepository(path)
    graph = build_graph(
        history=history,
        crm=MockCRM(),
        tickets=tickets,
        classifier=LowPriorityClassifier(),
    )
    state = AgentState(
        request_id=str(uuid4()),
        channel=Channel.WEB_CHAT,
        client_id="test-client",
        attachments_meta=[],
        timestamp=datetime(2026, 12, 21, tzinfo=UTC),
        history=[],
        text_raw="Жалоба: 12 декабря списали 3 500 ₽ с карты **** 1234.",
        text_model="",
        mask_map={},
        decision="pending",
        reasons=[],
    )
    final = graph.run(state)
    ticket = tickets.get(UUID(final.request_id))
    assert final.decision == "escalated"
    assert final.ticket_status == ticket.status
    assert ticket.priority is Priority.HIGH
    assert "Со слов клиента" in ticket.summary
    assert "3 500 RUB" in ticket.summary
    assert "12 декабря" in ticket.summary
    assert "3500" in str(ticket.entities["amounts"])


def test_old_tickets_table_is_migrated_with_status(tmp_path: Path) -> None:
    path = tmp_path / "old.sqlite3"
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.execute(
            "CREATE TABLE tickets (ticket_id TEXT PRIMARY KEY, request_id TEXT NOT NULL UNIQUE,"
            " client_id TEXT NOT NULL, product TEXT NOT NULL, queue TEXT NOT NULL,"
            " priority TEXT NOT NULL, entities_json TEXT NOT NULL, summary TEXT NOT NULL,"
            " draft TEXT NOT NULL, escalation_reason TEXT)"
        )
    repository = TicketRepository(path)
    repository.initialize()
    repository.initialize()
    with closing(sqlite3.connect(path)) as connection:
        columns = {row[1] for row in connection.execute("PRAGMA table_info(tickets)")}
    assert "status" in columns
