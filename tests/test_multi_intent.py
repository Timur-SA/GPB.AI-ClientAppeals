from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import Mock, patch
from uuid import UUID, uuid4

import numpy as np
from pipeline.agent_intake.crm import MockCRM
from pipeline.agent_intake.history import SQLiteHistory
from pipeline.agent_intake.replies import client_reply, reply_sources
from pipeline.agent_intake.tickets import TicketRepository
from pipeline.DataModels import (
    PENDING_DECISION,
    AgentState,
    Channel,
    Classification,
    Complexity,
    Priority,
    Sentiment,
)
from pipeline.orchestrator.build import build_graph
from pipeline.orchestrator.finalize import assert_consistent, finalize
from pipeline.orchestrator.splitting import (
    RuleSplitter,
    Splitter,
    boundary_candidates,
    boundary_features,
)
from pipeline.output_guardrail import GuardrailReason, GuardrailVerdict
from pipeline.retrieval.chunks import DEFAULT_SOURCE, SearchResult, load_chunks


def faq_chunk(chunk_id: str):
    return next(chunk for chunk in load_chunks(DEFAULT_SOURCE) if chunk.chunk_id == chunk_id)


def make_state(text: str, client_id: str = "test-client") -> AgentState:
    return AgentState(
        request_id=str(uuid4()),
        channel=Channel.WEB_CHAT,
        client_id=client_id,
        attachments_meta=[],
        timestamp=datetime(2026, 12, 24, 12, 0, tzinfo=UTC),
        history=[],
        text_raw=text,
        text_model="",
        mask_map={},
        decision=PENDING_DECISION,
        reasons=[],
    )


class PartClassifier:
    def classify(self, text: str, context: object = None) -> Classification:
        folded = text.casefold()
        if "кредит" in folded:
            return Classification(
                category="credits",
                subcategory="loan_payment",
                complexity=Complexity.COMPLEX,
                priority=Priority.NORMAL,
                sentiment=Sentiment.NEUTRAL,
                confidence=0.95,
                source="sklearn",
            )
        if "выписк" in folded or "счёт" in folded or "счет" in folded:
            return Classification(
                category="account_info",
                subcategory="balance_statement",
                complexity=Complexity.SIMPLE,
                priority=Priority.NORMAL,
                sentiment=Sentiment.NEUTRAL,
                confidence=0.95,
                source="sklearn",
            )
        if "комисси" in folded:
            return Classification(
                category="tariffs_fees",
                subcategory="fee_dispute",
                complexity=Complexity.SIMPLE,
                priority=Priority.NORMAL,
                sentiment=Sentiment.NEUTRAL,
                confidence=0.95,
                source="sklearn",
            )
        return Classification(
            category="payments_transfers",
            subcategory="sbp_limit",
            complexity=Complexity.SIMPLE,
            priority=Priority.NORMAL,
            sentiment=Sentiment.NEUTRAL,
            confidence=0.95,
            source="sklearn",
        )


def make_retrieval():
    search = Mock()
    chunk_by_marker = {
        "выписк": faq_chunk("faq-v1.0-5-3"),
        "счёт": faq_chunk("faq-v1.0-5-3"),
        "счет": faq_chunk("faq-v1.0-5-3"),
    }
    default_chunk = faq_chunk("faq-v1.0-2-1")

    def search_with_vector(text, product, version, chunk_ids=None):
        chunk = default_chunk
        for marker, candidate in chunk_by_marker.items():
            if marker in text.casefold():
                chunk = candidate
                break
        hit = SearchResult(chunk=chunk, score=1, bm25_score=1, dense_score=1)
        return [hit], np.array([1.0])

    search.search_with_vector.side_effect = search_with_vector
    search.encoder.identity = "multi-intent-test"
    reranker = Mock()
    reranker.score.side_effect = lambda query, passages: [1.0 for _ in passages]
    admission = Mock(threshold=0.5)
    admission.score.return_value = 0.99
    return search, reranker, admission


def run_multi(
    tmp_path: Path, text: str, *, splitter: Splitter | None = None
) -> tuple[AgentState, TicketRepository]:
    path = tmp_path / "agent.sqlite3"
    history = SQLiteHistory(path)
    history.initialize()
    tickets = TicketRepository(path)
    search, reranker, admission = make_retrieval()
    graph = build_graph(
        history=history,
        crm=MockCRM(),
        tickets=tickets,
        classifier=PartClassifier(),  # type: ignore[arg-type]
        retrieval=search,
        reranker=reranker,
        answerability=admission,
        splitter=splitter or RuleSplitter(),
    )
    final = finalize(graph.run(make_state(text)))
    return final, tickets


def test_rule_splitter_splits_explicit_markers_only() -> None:
    splitter = RuleSplitter()
    result = splitter.split(
        "Какой лимит переводов через СБП? Также верните комиссию за перевод 500 ₽."
    )
    assert result.is_multi
    assert len(result.parts) == 2
    assert result.boundaries[0].source == "rule"

    single = splitter.split("Какой лимит по карте?")
    assert not single.is_multi
    assert single.parts == ("Какой лимит по карте?",)


def test_hybrid_uses_model_only_for_ambiguous_boundaries() -> None:
    text = "Проверьте статус платежа и объясните, почему изменилась комиссия за перевод."
    rule_only = RuleSplitter().split(text)
    assert not rule_only.is_multi

    class ConstantScorer:
        def __init__(self, value: float) -> None:
            self.value = value

        def score(self, features: str) -> float:
            return self.value

    boundaries = boundary_candidates(text)
    assert boundaries
    assert boundary_features(boundaries[0])

    split = Splitter(scorer=ConstantScorer(0.9), threshold=0.5).split(text)
    assert split.is_multi
    assert split.boundaries[0].source == "ml"
    assert not Splitter(scorer=ConstantScorer(0.1), threshold=0.5).split(text).is_multi


def test_mixed_faq_and_escalated_intents_are_handled_separately(tmp_path: Path) -> None:
    final, tickets = run_multi(
        tmp_path,
        "Какой лимит переводов через СБП? Также верните комиссию за перевод 500 ₽.",
    )
    assert final.decision == "escalated"
    assert [intent.decision for intent in final.intents] == ["auto", "escalated"]
    assert final.intents[0].answer is not None
    assert final.reasons[0] == "financial_action"

    reply = client_reply(final)
    assert "Бесплатно" in reply
    assert "переданы специалисту" in reply
    sources = reply_sources(final)
    assert sources and sources[0].chunk_id == "faq-v1.0-2-1"

    ticket = tickets.get(UUID(final.request_id))
    assert final.ticket_queue == "human_review"
    assert ticket.escalation_reason == "financial_action"
    assert "Разбор по вопросам" in ticket.summary
    assert "автоответ отправлен" in ticket.summary
    assert "эскалация специалисту" in ticket.summary
    intent_entities = ticket.entities["intents"]
    assert isinstance(intent_entities, list)
    assert [item["decision"] for item in intent_entities if isinstance(item, dict)] == [
        "auto",
        "escalated",
    ]
    assert_consistent(final, ticket=ticket)


def test_mixed_faq_and_l2_intents_return_l2_summary(tmp_path: Path) -> None:
    final, tickets = run_multi(
        tmp_path,
        "Какой лимит переводов через СБП? Кроме того, хочу досрочно погасить кредит.",
    )
    assert final.decision == "l2"
    assert [intent.decision for intent in final.intents] == ["auto", "l2"]
    reply = client_reply(final)
    assert "Бесплатно" in reply
    assert "дополнительной проверки" in reply

    ticket = tickets.get(UUID(final.request_id))
    assert "Разбор по вопросам" in ticket.summary
    assert "передан специалисту L2" in ticket.summary
    assert ticket.product == "loans"
    assert_consistent(final, ticket=ticket)


def test_all_faq_intents_are_auto_answered(tmp_path: Path) -> None:
    final, tickets = run_multi(
        tmp_path,
        "Какой лимит переводов через СБП? Также как получить выписку по счёту?",
    )
    assert final.decision == "auto"
    assert [intent.decision for intent in final.intents] == ["auto", "auto"]
    reply = client_reply(final)
    assert reply.count("Источник:") == 2
    sources = reply_sources(final)
    assert {source.chunk_id for source in sources} == {"faq-v1.0-2-1", "faq-v1.0-5-3"}

    ticket = tickets.get(UUID(final.request_id))
    assert ticket.status == "auto-resolved"
    assert final.reply_sent is True
    assert_consistent(final, ticket=ticket)


def test_consecutive_questions_split_without_conjunctions_even_below_threshold() -> None:
    text = "Какой лимит по карте? Где выписка?"

    class LowScore:
        def score(self, features: str) -> float:
            return 0.26

    result = Splitter(scorer=LowScore(), threshold=0.5).split(text)
    assert result.is_multi
    assert result.parts == ("Какой лимит по карте?", "Где выписка?")
    assert result.boundaries[0].source == "rule"


def test_consecutive_questions_are_separate_intents_in_ticket(tmp_path: Path) -> None:
    final, tickets = run_multi(
        tmp_path,
        "Какой лимит по карте? Где оформить кредит?",
    )
    assert len(final.intents) == 2
    assert [intent.text_l2 for intent in final.intents] == [
        "Какой лимит по карте?",
        "Где оформить кредит?",
    ]
    ticket = tickets.get(UUID(final.request_id))
    assert "Разбор по вопросам" in ticket.summary
    assert "1." in ticket.summary and "2." in ticket.summary
    assert_consistent(final, ticket=ticket)


def test_guardrail_rejection_hides_all_multi_intent_answers(tmp_path: Path) -> None:
    calls = {"count": 0}

    def verdict(*args, **kwargs):
        calls["count"] += 1
        if calls["count"] == 2:
            return GuardrailVerdict(GuardrailReason.PII)
        return GuardrailVerdict(None)

    with patch(
        "pipeline.orchestrator.nodes.resolution.check_verified_answer",
        side_effect=verdict,
    ):
        final, tickets = run_multi(
            tmp_path,
            "Какой лимит переводов через СБП? Также как получить выписку по счёту?",
        )

    assert final.decision == "escalated"
    assert final.reasons == ["system_fallback"]
    assert all(intent.decision == "escalated" for intent in final.intents)
    assert all(intent.answer is None for intent in final.intents)

    reply = client_reply(final)
    assert reply == "Обращение принято и передано специалисту для проверки."
    assert "Бесплатно" not in reply
    assert reply_sources(final) == []
    assert final.reply_sent is False

    ticket = tickets.get(UUID(final.request_id))
    assert "автоответ отправлен" not in ticket.summary
    assert "эскалация специалисту" in ticket.summary
    assert_consistent(final, ticket=ticket)
