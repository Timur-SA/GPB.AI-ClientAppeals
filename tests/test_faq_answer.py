from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import Mock, patch
from uuid import uuid4

import numpy as np
from fastapi.testclient import TestClient
from pipeline.agent_intake.main import create_app
from pipeline.answers import build_faq_answer, check_verified_answer, format_citation
from pipeline.DataModels import (
    AgentState,
    Channel,
    Classification,
    Complexity,
    Priority,
    Sentiment,
)
from pipeline.orchestrator.build import build_graph
from pipeline.orchestrator.policy import is_individual_calculation, requires_l2
from pipeline.output_guardrail import GuardrailReason
from pipeline.output_guardrail.quantities import check_quantities
from pipeline.retrieval.chunks import DEFAULT_SOURCE, SearchResult, load_chunks


def faq_chunk(chunk_id: str = "faq-v1.0-2-1"):
    return next(chunk for chunk in load_chunks(DEFAULT_SOURCE) if chunk.chunk_id == chunk_id)


def sample_classification() -> Classification:
    return Classification(
        category="payments_transfers",
        subcategory="sbp_limit",
        complexity=Complexity.SIMPLE,
        priority=Priority.NORMAL,
        sentiment=Sentiment.NEUTRAL,
        confidence=0.95,
    )


def test_faq_answer_cites_document_section_version_date_and_link() -> None:
    chunk = faq_chunk()
    answer = build_faq_answer(chunk)
    assert answer is not None
    assert answer.body.startswith("Бесплатно")
    assert "Часто задаваемые вопросы (FAQ)" in answer.text
    assert chunk.section in answer.text
    assert f"версия {chunk.version}" in answer.text
    assert f"дата {chunk.date.isoformat()}" in answer.text
    assert str(chunk.source_url) in answer.text
    assert check_verified_answer(answer, chunk, sample_classification()).allowed
    assert check_quantities(answer.body, chunk)


def test_guardrail_blocks_invented_numbers_and_citation_changes() -> None:
    chunk = faq_chunk()
    answer = build_faq_answer(chunk)
    assert answer is not None
    invented = "Ставка — 999 999 ₽ в месяц."
    tampered = answer.model_copy(
        update={"body": invented, "text": f"{invented}\n\n{answer.text.split('\n\n', 1)[1]}"}
    )
    verdict = check_verified_answer(tampered, chunk, sample_classification())
    assert not verdict.allowed
    assert verdict.reason is GuardrailReason.UNSUPPORTED_QUANTITY
    changed_citation = answer.model_copy(update={"date": "2020-01-01"})
    assert (
        check_verified_answer(changed_citation, chunk, sample_classification()).reason
        is GuardrailReason.SOURCE_MISMATCH
    )
    pii_body = f"{answer.body} demo@example.test"
    with_pii = answer.model_copy(
        update={"body": pii_body, "text": f"{pii_body}\n\n{format_citation(chunk)}"}
    )
    assert (
        check_verified_answer(with_pii, chunk, sample_classification()).reason
        is GuardrailReason.PII
    )


def test_non_faq_chunk_has_no_faq_answer() -> None:
    chunk = next(
        chunk for chunk in load_chunks(DEFAULT_SOURCE) if chunk.chunk_id == "transfers-v1.0-3"
    )
    assert build_faq_answer(chunk) is None


def state_with_text(text: str) -> AgentState:
    return AgentState(
        request_id=str(uuid4()),
        channel=Channel.WEB_CHAT,
        client_id="test-client",
        attachments_meta=[],
        timestamp=datetime(2026, 12, 16, 12, 0, tzinfo=UTC),
        history=[],
        text_raw=text,
        text_model=text,
        mask_map={},
        classification=Classification(
            category="deposits",
            subcategory="deposit_rate",
            complexity=Complexity.SIMPLE,
            priority=Priority.NORMAL,
            confidence=0.99,
        ),
        decision="pending",
        reasons=[],
    )


def test_individual_calculation_goes_to_l2() -> None:
    assert is_individual_calculation("Рассчитайте, сколько я получу по вкладу 100 000 ₽ под 12%")
    assert is_individual_calculation("Посчитайте мой ежемесячный платёж по кредиту")
    assert not is_individual_calculation("Какая ставка по вкладу?")
    assert requires_l2(state_with_text("Рассчитайте мой доход по вкладу"))


def test_account_info_maps_to_reviewed_faq_and_trace_has_date_and_usage(tmp_path: Path) -> None:
    chunk = faq_chunk("faq-v1.0-5-3")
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
        category="account_info",
        subcategory="balance_statement",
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
        app = create_app(tmp_path / "agent.sqlite3")
    payload = {
        "text": "Где взять выписку по счёту?",
        "client_id": "contract-client",
        "channel": "web_chat",
        "attachments_meta": [],
        "timestamp": "2026-12-21T12:00:00+03:00",
    }
    with TestClient(app) as client:
        response = client.post("/v1/messages", json=payload)
        assert response.status_code == 201
        data = response.json()
        assert data["decision"] == "auto"
        assert chunk.section in data["reply"]
        trace = client.get(f"/v1/requests/{data['request_id']}/trace").json()["trace"]
    assert search.search_with_vector.call_args.kwargs["product"] == frozenset({"dbo_tech"})
    assert search.search_with_vector.call_args.kwargs["chunk_ids"] == frozenset({"faq-v1.0-5-3"})
    retrieval = next(event for event in trace if event["node"] == "retrieval")
    details = retrieval["details"]
    assert details["sources"][0]["date"] == chunk.date.isoformat()
    assert details["prompt_tokens"] == 0
    assert details["completion_tokens"] == 0
    assert details["cost_rub"] == 0.0
    assert details["answer_generated"] is True
    assert details["reply_verified"] is True
