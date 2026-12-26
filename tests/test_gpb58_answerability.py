import json
from math import exp

import numpy as np
import pytest
from pipeline.retrieval.answerability import DEFAULT_HEAD, BGEAnswerability
from pipeline.retrieval.bge import BGEEncoder
from pipeline.retrieval.chunks import DEFAULT_SOURCE, load_chunks
from pipeline.retrieval.constraints import (
    covers_quantitative_constraints,
    quantitative_constraints_enabled,
)
from pipeline.retrieval.dense import Vectors


class StubEncoder:
    identity = BGEEncoder.identity
    dimension = BGEEncoder.dimension

    def __init__(self) -> None:
        self.calls = 0

    def query(self, text: str) -> Vectors:
        self.calls += 1
        return np.ones(self.dimension, dtype=np.float32) / np.float32(self.dimension**0.5)

    def passages(self, texts: list[str]) -> Vectors:
        raise AssertionError("The answerability classifier only uses query embeddings")


def test_exported_head_matches_logistic_regression_and_reuses_vector() -> None:
    encoder = StubEncoder()
    model = BGEAnswerability(encoder)
    head = json.loads(DEFAULT_HEAD.read_text(encoding="utf-8"))
    vector = encoder.query("question").tolist()
    encoder.calls = 0
    relevance = 2.5
    logit = float(np.dot(head["coefficients"], [*vector, relevance / 5.0]) + head["intercept"])
    assert model.score("question", relevance, vector, encoder.identity) == pytest.approx(
        1 / (1 + exp(-logit)), abs=1e-12
    )
    assert encoder.calls == 0
    assert model.score("question", relevance, [0.0], "different-encoder") == pytest.approx(
        model.score("question", relevance, vector, encoder.identity)
    )
    assert encoder.calls == 1


@pytest.mark.parametrize("invalid", [float("nan"), float("inf"), -float("inf")])
def test_answerability_rejects_invalid_scores(invalid: float) -> None:
    encoder = StubEncoder()
    model = BGEAnswerability(encoder)
    vector = encoder.query("question").tolist()
    with pytest.raises(ValueError):
        model.score("question", invalid, vector, encoder.identity)
    vector[0] = invalid
    with pytest.raises(ValueError):
        model.score("question", 0.0, vector, encoder.identity)


@pytest.mark.parametrize(
    ("question", "chunk_id", "covered"),
    [
        (
            "Какой лимит по числу переводов СБП за одну минуту применяется ко всем клиентам?",
            "faq-v1.0-2-1",
            False,
        ),
        ("Сколько переводов разрешено за час?", "faq-v1.0-2-1", False),
        ("Какой срок перевода по СБП?", "faq-v1.0-2-1", False),
        ("Какой срок перевода по СБП?", "transfers-v1.0-2-1", True),
        (
            "Какая комиссия взимается в рамках бесплатного месячного лимита СБП?",
            "faq-v1.0-2-1",
            True,
        ),
        ("Какой лимит на переводы по СБП?", "faq-v1.0-2-1", True),
        ("Какой суммарный лимит СБП в месяц?", "faq-v1.0-2-1", False),
        ("Какой лимит СБП в месяц?", "transfers-v1.0-2-3", False),
        ("Какой бесплатный лимит СБП в месяц?", "transfers-v1.0-2-1", True),
        ("Какой бесплатный лимит в сутки?", "transfers-v1.0-2-3", False),
        ("Какой лимит СБП в сутки и месяц?", "transfers-v1.0-2-1", False),
        ("Какой суточный лимит по СБП?", "transfers-v1.0-2-3", False),
        ("Какой лимит переводов в суткu?", "transfers-v1.0-2-3", False),
        ("Какой лимит на перевод по CБП?", "transfers-v1.0-2-1", False),
        ("Каков недельный лимит переводов?", "faq-v1.0-2-1", False),
        ("Какой лимит за календарную неделю?", "faq-v1.0-2-1", False),
        ("Какой лимит за два месяца?", "faq-v1.0-2-1", False),
        ("Какой лимит за 2 месяца?", "faq-v1.0-2-1", False),
        ("Какой лимит за квартал?", "faq-v1.0-2-1", False),
        ("Какой лимит без комиссии в сутки?", "faq-v1.0-2-1", False),
        ("Какой месячный лимит в рублях?", "faq-v1.0-2-1", True),
        ("Какой лимит на переводы в другой банк?", "faq-v1.0-2-1", True),
        ("Какой лимит на переводы у другого банка?", "faq-v1.0-2-1", False),
        ("Какой лимит на переводы в евро?", "faq-v1.0-2-1", False),
        ("Какой лимит в USD?", "faq-v1.0-2-1", False),
        ("Какой лимит у меня остался?", "faq-v1.0-2-1", False),
        ("Какой лимит на переводы для юридических лиц?", "faq-v1.0-2-1", False),
        ("Сколько таких операций разрешено?", "faq-v1.0-2-1", False),
        ("Каков лимит переводов за декаду?", "faq-v1.0-2-1", False),
        ("Какой лимит в дирхамах?", "faq-v1.0-2-1", False),
        ("Какой лимит в белорусских рублях?", "faq-v1.0-2-1", False),
        ("Какой лимит для нерезидентов?", "faq-v1.0-2-1", False),
        ("Какой лимит для самозанятых?", "faq-v1.0-2-1", False),
        ("Какой лимит по зарплатному тарифу?", "faq-v1.0-2-1", False),
        ("Какой лимит через банкомат?", "faq-v1.0-2-1", False),
        ("Какой лимит по СБП? Мой адрес [EMAIL_1].", "faq-v1.0-2-1", True),
        ("Какой мой текущий лимит?", "faq-v1.0-2-1", False),
        ("Какой месячный лимит переводов с карты на карту?", "cards-v1.0-2-3", False),
        ("Какой суточный лимит переводов с карты на карту?", "cards-v1.0-2-3", True),
        ("Какой месячный лимит снятия наличных?", "cards-v1.0-2-3", True),
        (
            "Какая точная ставка по вкладу Накопительный на четыре месяца?",
            "deposits-v1.0-2-1",
            False,
        ),
        ("От чего зависит ставка по вкладу?", "deposits-v1.0-2-1", True),
        ("Сколько месяцев хранится история чатов с поддержкой в приложении?", "dbo-v1.0-8", False),
        ("Какой лимит по карте на снятие наличных?", "cards-v1.0-5", False),
        ("Какой лимит снятия наличных в сутки?", "cards-v1.0-2-3", True),
        ("Чем отличается курс в день покупки от курса обработки?", "cards-v1.0-7", True),
    ],
)
def test_quantitative_constraints(question: str, chunk_id: str, covered: bool) -> None:
    chunk = next(chunk for chunk in load_chunks(DEFAULT_SOURCE) if chunk.chunk_id == chunk_id)
    assert covers_quantitative_constraints(question, chunk) is covered


def test_count_constraint_distinguishes_amount_per_operation_from_number_of_operations() -> None:
    chunk = next(c for c in load_chunks(DEFAULT_SOURCE) if c.chunk_id == "transfers-v1.0-2-1")
    question = "Сколько переводов разрешено за минуту?"
    monetary = chunk.model_copy(update={"text": "До 600 000 ₽ за 1 перевод. Зачисление за минуту."})
    count = chunk.model_copy(update={"text": "Разрешено не более 10 переводов за минуту."})
    assert not covers_quantitative_constraints(question, monetary)
    assert covers_quantitative_constraints(question, count)


def test_quantitative_constraints_cannot_be_disabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("AGENT_QUANTITATIVE_CONSTRAINTS", raising=False)
    assert quantitative_constraints_enabled() is True
    monkeypatch.setenv("AGENT_QUANTITATIVE_CONSTRAINTS", "0")
    assert quantitative_constraints_enabled() is True
    monkeypatch.setenv("AGENT_QUANTITATIVE_CONSTRAINTS", "1")
    assert quantitative_constraints_enabled() is True


@pytest.mark.parametrize("chunk_id", ["transfers-v1.0-2-3", "transfers-v1.0-2-1", "faq-v1.0-2-1"])
@pytest.mark.parametrize(
    "question",
    [
        "Какой суммарный лимит по СБП?",
        "Какой бесплатный лимит СБП в месяц и какой суммарный лимит СБП в месяц?",
    ],
)
def test_aggregate_limit_needs_its_own_evidence(question, chunk_id):
    source = next(c for c in load_chunks(DEFAULT_SOURCE) if c.chunk_id == chunk_id)
    assert not covers_quantitative_constraints(question, source)


def test_aggregate_transfer_table_coverage():
    source = next(c for c in load_chunks(DEFAULT_SOURCE) if c.chunk_id == "transfers-v1.0-2-3")
    assert covers_quantitative_constraints("Какой суммарный лимит переводов в сутки?", source)
