from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pytest
from fastapi.testclient import TestClient
from pipeline.agent_intake.main import create_app
from pipeline.answers import build_faq_answer
from pipeline.DataModels import Classification, Complexity, Priority, Sentiment
from pipeline.orchestrator.build import build_graph
from pipeline.retrieval.chunks import DEFAULT_SOURCE, SearchResult, load_chunks
from pipeline.retrieval.faq_cache import FAQCache


def faq_chunk():
    return next(chunk for chunk in load_chunks(DEFAULT_SOURCE) if chunk.chunk_id == "faq-v1.0-2-1")


def sample_classification() -> Classification:
    return Classification(
        category="payments_transfers",
        subcategory="sbp_limit",
        complexity=Complexity.SIMPLE,
        priority=Priority.NORMAL,
        sentiment=Sentiment.NEUTRAL,
        confidence=0.95,
    )


def test_cache_checks_category_product_version_and_similarity() -> None:
    chunk = faq_chunk()
    answer = build_faq_answer(chunk)
    assert answer is not None
    cache = FAQCache(similarity_threshold=0.95)
    cache.store(
        "Какой лимит на переводы по СБП?",
        category="payments_transfers",
        chunk=chunk,
        answer=answer,
        classification=sample_classification(),
        vector=[1.0, 0.0],
        encoder_identity="encoder",
    )
    products = frozenset({"payments_transfers"})
    chunk_ids = frozenset({"faq-v1.0-2-1"})
    assert (
        cache.lookup_exact(
            "какой лимит на переводы по сбп",
            category="payments_transfers",
            products=products,
            version="1.0",
            chunk_ids=chunk_ids,
        )
        is not None
    )
    assert (
        cache.lookup_exact(
            "другой вопрос",
            category="payments_transfers",
            products=products,
            version="1.0",
            chunk_ids=chunk_ids,
        )
        is None
    )
    assert (
        cache.lookup_exact(
            "Какой лимит на переводы по СБП?",
            category="cards",
            products=products,
            version="1.0",
            chunk_ids=chunk_ids,
        )
        is None
    )
    assert (
        cache.lookup_exact(
            "Какой лимит на переводы по СБП?",
            category="payments_transfers",
            products=frozenset({"cards"}),
            version="1.0",
            chunk_ids=chunk_ids,
        )
        is None
    )
    assert (
        cache.lookup_exact(
            "Какой лимит на переводы по СБП?",
            category="payments_transfers",
            products=products,
            version="2.0",
            chunk_ids=chunk_ids,
        )
        is None
    )
    semantic_query = "Какой лимит на переводы по СБП?"
    assert (
        cache.lookup_semantic(
            [1.0, 0.0],
            encoder_identity="encoder",
            query=semantic_query,
            category="payments_transfers",
            products=products,
            version="1.0",
            chunk_ids=chunk_ids,
        )
        is not None
    )
    assert (
        cache.lookup_semantic(
            [0.0, 1.0],
            encoder_identity="encoder",
            query=semantic_query,
            category="payments_transfers",
            products=products,
            version="1.0",
            chunk_ids=chunk_ids,
        )
        is None
    )
    assert (
        cache.lookup_semantic(
            [1.0, 0.0],
            encoder_identity="other",
            query=semantic_query,
            category="payments_transfers",
            products=products,
            version="1.0",
            chunk_ids=chunk_ids,
        )
        is None
    )
    assert (
        cache.lookup_semantic(
            [1.0, 0.0],
            encoder_identity="encoder",
            query=semantic_query,
            category="cards",
            products=products,
            version="1.0",
            chunk_ids=chunk_ids,
        )
        is None
    )
    assert (
        cache.lookup_semantic(
            [1.0, 0.0],
            encoder_identity="encoder",
            query=semantic_query,
            category="payments_transfers",
            products=products,
            version="2.0",
            chunk_ids=chunk_ids,
        )
        is None
    )
    stats = cache.stats()
    assert stats["entries"] == 1
    assert stats["exact_hits"] == 1
    assert stats["semantic_hits"] == 1


def test_cache_rejects_question_with_uncovered_quantitative_condition() -> None:
    chunk = faq_chunk()
    answer = build_faq_answer(chunk)
    assert answer is not None
    cache = FAQCache()
    cache.store(
        "Какой лимит на переводы по СБП?",
        category="payments_transfers",
        chunk=chunk,
        answer=answer,
        classification=sample_classification(),
        vector=[1.0, 0.0],
        encoder_identity="encoder",
    )
    hit = cache.lookup_exact(
        "Какой лимит по числу переводов СБП за одну минуту?",
        category="payments_transfers",
        products=frozenset({"payments_transfers"}),
        version="1.0",
        chunk_ids=frozenset({"faq-v1.0-2-1"}),
    )
    assert hit is None


def test_cache_does_not_return_tampered_answer() -> None:
    chunk = faq_chunk()
    answer = build_faq_answer(chunk)
    assert answer is not None
    tampered = answer.model_copy(update={"body": "Ставка 999 999 ₽", "text": "Ставка 999 999 ₽"})
    cache = FAQCache()
    cache.store(
        "Какой лимит на переводы по СБП?",
        category="payments_transfers",
        chunk=chunk,
        answer=tampered,
        classification=sample_classification(),
        vector=[1.0, 0.0],
        encoder_identity="encoder",
    )
    assert (
        cache.lookup_exact(
            "Какой лимит на переводы по СБП?",
            category="payments_transfers",
            products=frozenset({"payments_transfers"}),
            version="1.0",
            chunk_ids=frozenset({"faq-v1.0-2-1"}),
        )
        is None
    )


def app_with_mock_search(tmp_path: Path, search: Mock):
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
    return app, reranker


def message(text: str) -> dict[str, object]:
    return {
        "text": text,
        "channel": "web_chat",
        "client_id": "test-client",
        "attachments_meta": [],
        "timestamp": "2026-12-21T12:00:00+03:00",
    }


def test_repeated_and_similar_questions_use_cache_and_keep_metrics(tmp_path: Path) -> None:
    chunk = faq_chunk()
    search = Mock()
    search.search_with_vector.return_value = (
        [SearchResult(chunk=chunk, score=1, bm25_score=1, dense_score=1)],
        np.array([1.0]),
    )
    search.encoder.identity = "contract-test"
    app, reranker = app_with_mock_search(tmp_path, search)
    first_text = "Какая комиссия взимается в рамках лимита СБП?"
    with TestClient(app) as client:
        first = client.post("/v1/messages", json=message(first_text)).json()
        assert first["decision"] == "auto"
        assert search.search_with_vector.call_count == 1
        second = client.post(
            "/v1/messages", json=message("какая комиссия взимается в рамках лимита сбп")
        ).json()
        assert second["decision"] == "auto"
        assert search.search_with_vector.call_count == 1
        second_trace = client.get(f"/v1/requests/{second['request_id']}/trace").json()["trace"]
        retrieval = next(event["details"] for event in second_trace if event["node"] == "retrieval")
        assert retrieval["cache_hit"] is True
        assert retrieval["cache_layer"] == "exact"
        third = client.post("/v1/messages", json=message("Условия бесплатного лимита СБП?")).json()
        assert third["decision"] == "auto"
        assert search.search_with_vector.call_count == 2
        third_trace = client.get(f"/v1/requests/{third['request_id']}/trace").json()["trace"]
        retrieval = next(event["details"] for event in third_trace if event["node"] == "retrieval")
        assert retrieval["cache_hit"] is True
        assert retrieval["cache_layer"] == "semantic"
        assert reranker.score.call_count == 1
        assert retrieval["cache_stats"]["exact_hits"] == 1
        assert retrieval["cache_stats"]["semantic_hits"] == 1
        assert retrieval["cache_stats"]["hit_rate"] == pytest.approx(2 / 3)
        assert retrieval["cost_rub"] == 0.0
