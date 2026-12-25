from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pytest
from fastapi.testclient import TestClient
from pipeline.agent_intake.main import create_app
from pipeline.DataModels import Classification, Complexity, Priority, Sentiment
from pipeline.orchestrator.build import build_graph
from pipeline.retrieval.chunks import DEFAULT_SOURCE, SearchResult, load_chunks


@pytest.mark.parametrize("endpoint", ["/v1/messages", "/v1/channels/web_chat/messages"])
def test_f37_reply_and_source_contract(tmp_path: Path, endpoint: str) -> None:
    chunk = next(c for c in load_chunks(DEFAULT_SOURCE) if c.chunk_id == "faq-v1.0-2-1")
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
        app = create_app(tmp_path / "agent.sqlite3", allow_demo_auto=True)
    payload = {
        "text": "Какая комиссия взимается в рамках бесплатного месячного лимита СБП?",
        "client_id": "contract-client",
        "channel": "web_chat",
        "attachments_meta": [],
        "timestamp": "2026-12-21T12:00:00+03:00",
    }
    with TestClient(app) as client:
        response = client.post(endpoint, json=payload)
        assert response.status_code == 201
        data = response.json()
        assert data["decision"] == "auto"
        assert "Бесплатно" in data["reply"]
        assert chunk.section in data["reply"]
        assert f"версия {chunk.version}" in data["reply"]
        assert f"дата {chunk.date.isoformat()}" in data["reply"]
        assert str(chunk.source_url) in data["reply"]
        assert "response" not in data
        source = data["sources"][0]
        assert source["document_name"] == "Часто задаваемые вопросы (FAQ)"
        assert source["section"] == chunk.section
        assert source["effective_date"] == chunk.date.isoformat()
        assert source["version"] == chunk.version
        assert source["source_url"] == str(chunk.source_url)
    # A finished checkpoint must preserve the admitted answer after a restart,
    # even when the new process does not load search or admission models.
    with TestClient(create_app(tmp_path / "agent.sqlite3")) as restarted:
        retry = restarted.post(endpoint, json={**payload, "request_id": data["request_id"]})
        assert retry.status_code == 201
        assert retry.json() == data
