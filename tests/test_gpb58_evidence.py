import pytest
from pipeline.retrieval.chunks import DEFAULT_SOURCE, load_chunks
from scripts.gpb58_rule_baseline import evidence_span

_CREDIT_QUESTION = (
    "Можно ли уменьшить ежемесячный платёж при частичном досрочном погашении кредита?"
)
_POSITIVE = "При частичном погашении выберите уменьшение платежа или сокращение срока."


@pytest.mark.parametrize(
    "text",
    [
        "При частичном погашении нельзя выбрать уменьшение платежа.",
        "При частичном погашении можно выбрать уменьшение платежа или сокращение срока "
        "только при отдельном согласии банка.",
        "Для продукта А при частичном погашении можно выбрать уменьшение платежа или сокращение срока.",
        _POSITIVE + "\nПри просрочке нельзя выбрать уменьшение платежа.",
        "При частичном погашении выберите уменьшение срока или перенос платежа на другой день.",
    ],
)
def test_credit_requires_unqualified_support(text: str) -> None:
    chunk = next(c for c in load_chunks(DEFAULT_SOURCE) if c.chunk_id == "faq-v1.0-4-2")
    assert (
        evidence_span(_CREDIT_QUESTION, chunk.model_copy(update={"text": text}), version="1.0")
        is None
    )


def test_credit_preserves_original_supporting_sentence() -> None:
    chunk = next(c for c in load_chunks(DEFAULT_SOURCE) if c.chunk_id == "faq-v1.0-4-2")
    assert evidence_span(_CREDIT_QUESTION, chunk, version="1.0") == _POSITIVE
    assert evidence_span(_CREDIT_QUESTION, chunk, version="9.0") is None
    assert (
        evidence_span(
            _CREDIT_QUESTION, chunk.model_copy(update={"product": "credit_cards"}), version="1.0"
        )
        is None
    )


def test_card_checks_interval_and_personal_scope() -> None:
    chunk = next(c for c in load_chunks(DEFAULT_SOURCE) if c.chunk_id == "cards-v1.0-2-3")
    daily = "Сколько наличных можно снять за сутки с дебетовой карты по умолчанию?"
    quote = evidence_span(daily, chunk, version="1.0")
    assert quote and "Снятие наличных в сутки" in quote
    monthly = evidence_span(daily.replace("за сутки", "за месяц"), chunk, version="1.0")
    assert monthly and "1 500 000 ₽" in monthly and "300 000 ₽" not in monthly
    assert (
        evidence_span(daily.replace("с дебетовой", "с моей дебетовой"), chunk, version="1.0")
        is None
    )


def test_transfer_requires_status_definition() -> None:
    chunk = next(c for c in load_chunks(DEFAULT_SOURCE) if c.chunk_id == "transfers-v1.0-3")
    question = "Как понимать статус «отклонён» у перевода?"
    quote = evidence_span(question, chunk, version="1.0")
    assert quote and "Перевод не выполнен" in quote
    changed = chunk.model_copy(
        update={"text": "| Отклонён | Статус не означает, что перевод не выполнен |"}
    )
    assert evidence_span(question, changed, version="1.0") is None


def test_conflicting_default_limits_are_rejected() -> None:
    chunk = next(c for c in load_chunks(DEFAULT_SOURCE) if c.chunk_id == "cards-v1.0-2-3")
    second_table = chunk.text.replace("300 000 ₽", "200 000 ₽")
    conflict = chunk.model_copy(update={"text": f"{chunk.text}\n\n{second_table}"})
    question = "Сколько наличных можно снять за сутки с дебетовой карты по умолчанию?"
    assert evidence_span(question, conflict, version="1.0") is None


def test_conflicting_daily_limits_in_same_table_are_rejected() -> None:
    chunk = next(c for c in load_chunks(DEFAULT_SOURCE) if c.chunk_id == "cards-v1.0-2-3")
    daily_row = "| Снятие наличных в сутки | 300 000 ₽ |"
    conflicting_text = chunk.text.replace(
        daily_row, daily_row + "\n| Снятие наличных в сутки | 200 000 ₽ |"
    )
    question = "Сколько наличных можно снять за сутки с дебетовой карты по умолчанию?"
    assert (
        evidence_span(question, chunk.model_copy(update={"text": conflicting_text}), version="1.0")
        is None
    )


def test_renewal_quote_keeps_the_contract_condition() -> None:
    chunk = next(c for c in load_chunks(DEFAULT_SOURCE) if c.chunk_id == "deposits-v1.0-6")
    general = "На какую дату берут ставку при автоматическом продлении вклада?"
    quote = evidence_span(general, chunk, version="1.0")
    assert quote and "Если договором предусмотрена" in quote and "на дату пролонгации" in quote
    assert evidence_span("По какой ставке продлят мой вклад?", chunk, version="1.0") is None
    changed = chunk.model_copy(
        update={"text": chunk.text.replace("на дату пролонгации", "на дату открытия")}
    )
    assert evidence_span(general, changed, version="1.0") is None


def test_credit_navigation_requires_both_requested_fields() -> None:
    chunk = next(c for c in load_chunks(DEFAULT_SOURCE) if c.chunk_id == "faq-v1.0-4-1")
    general = "Где в приложении найти дату следующего платежа и остаток по кредиту?"
    quote = evidence_span(general, chunk, version="1.0")
    assert quote and "Дата, сумма, остаток" in quote and "«Кредиты»" in quote
    assert (
        evidence_span("Какие у меня остаток и дата платежа по кредиту?", chunk, version="1.0")
        is None
    )
    changed = chunk.model_copy(update={"text": chunk.text.replace("сумма, остаток и", "сумма и")})
    assert evidence_span(general, changed, version="1.0") is None


def test_general_qr_instructions_do_not_cover_transaction_status() -> None:
    chunk = next(c for c in load_chunks(DEFAULT_SOURCE) if c.chunk_id == "transfers-v1.0-7")
    assert evidence_span(
        "Как сканировать QR-код продавца для оплаты через СБП?", chunk, version="1.0"
    )
    assert not evidence_span("Почему моя оплата по QR через СБП не прошла?", chunk, version="1.0")


def test_statement_must_not_be_embedded_in_denial() -> None:
    question = "Распространяется ли льготный период кредитной карты на переводы?"
    chunk = next(c for c in load_chunks(DEFAULT_SOURCE) if c.chunk_id == "cards-v1.0-3-2")
    quote = evidence_span(question, chunk, version="1.0")
    assert quote and "в грейс не входят" in quote
    changed = chunk.model_copy(update={"text": f"Ошибочно утверждать, что {quote.lower()}"})
    assert not evidence_span(question, changed, version="1.0")


def test_faq_requires_exact_question_and_preserves_full_answer() -> None:
    chunk = next(c for c in load_chunks(DEFAULT_SOURCE) if c.chunk_id == "faq-v1.0-1-2")
    question = "Сколько изготавливается новая карта?"
    expected = chunk.text.split("\n\n", 2)[2]
    assert evidence_span(question.upper(), chunk, version="1.0") == expected
    assert evidence_span(question, chunk, version="9.0") is None
    assert evidence_span("Сколько ещё изготавливается моя карта?", chunk, version="1.0") is None
    malformed = chunk.model_copy(update={"section": "Другой вопрос"})
    assert evidence_span(question, malformed, version="1.0") is None


@pytest.mark.parametrize(
    "score, accepted",
    [(-3.001, False), (-3.0, True), (0.0, True), (float("nan"), False), (float("inf"), False)],
)
def test_reranker_floor_also_requires_exact_evidence(score: float, accepted: bool) -> None:
    from scripts.gpb58_rule_baseline import supported_excerpt

    chunk = next(c for c in load_chunks(DEFAULT_SOURCE) if c.chunk_id == "faq-v1.0-1-2")
    assert (
        bool(supported_excerpt("Сколько изготавливается новая карта?", chunk, score, version="1.0"))
        is accepted
    )
    assert supported_excerpt("Готова ли моя карта?", chunk, score, version="1.0") is None
