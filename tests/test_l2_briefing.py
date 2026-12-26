from dataclasses import dataclass
from decimal import Decimal

import pytest
from pipeline.agent_intake.tools import PREPARE_TEXT
from pipeline.l2.briefing import build_l2_briefing
from pipeline.l2.entities import extract_entities
from pydantic import HttpUrl


@dataclass(frozen=True)
class Chunk:
    chunk_id: str = "transfers-v1.0-4"
    product: str = "payments_transfers"
    version: str = "1.0"
    section: str = "4. Возврат и розыск перевода"
    source_url: HttpUrl = HttpUrl("https://example.test/guide")
    text: str = "4. Возврат и розыск перевода\n\nЕсли перевод не дошёл, специалист проверяет статус операции."


@pytest.mark.parametrize(
    ("text", "amount", "currency"),
    [
        ("Списали 3 500 ₽.", "3500", "RUB"),
        ("Вернули 12\u202f345,90 рублей", "12345.90", "RUB"),
        ("Перевёл 1,5 тыс. руб.", "1500", "RUB"),
        ("На вкладе 2 млн ₽", "2000000", "RUB"),
        ("Комиссия 25.50 USD", "25.50", "USD"),
        ("Сумма −17 €", "-17", "EUR"),
        ("Списали 1.234,56 EUR.", "1234.56", "EUR"),
        ("Вернули 1.234.567,89 EUR.", "1234567.89", "EUR"),
    ],
)
def test_extract_explicit_money(text: str, amount: str, currency: str) -> None:
    (money,) = extract_entities(text, {}).amounts
    assert money.amount == Decimal(amount)
    assert money.currency == currency


def test_distinguishes_dates_amounts_and_preserves_partial_dates() -> None:
    entities = extract_entities(
        "12 декабря списали 3 500 ₽, вчера вернули 10 руб., 2026-03-22 и "
        "29.02.1900, 29/02/2024, 31 апреля, 03.04.26, 3.50 EUR, 45.16.2026",
        {},
    )
    assert entities.dates == ("12 декабря", "вчера", "2026-03-22", "29/02/2024", "03.04.26")
    assert tuple(m.amount for m in entities.amounts) == tuple(map(Decimal, ("3500", "10", "3.50")))


def test_does_not_infer_facts_from_bare_identifiers_or_fractions() -> None:
    entities = extract_entities("Заявка 5342. Версия 1.0. Ставка 12.50%. 1111222233334444 ₽", {})
    assert entities.dates == ()
    assert entities.amounts == ()
    assert entities.card_masks == ()


def test_products_are_deduplicated_in_text_order() -> None:
    entities = extract_entities("Кредитная карта, кредит, перевод и вклад, ещё раз перевод", {})
    assert entities.products == ("cards", "credits", "payments_transfers", "deposits")


def test_card_masks_remain_literal_and_tags_only_use_safe_mapped_values() -> None:
    entities = extract_entities(
        "Карта ••••\u202f9876. Затем [CARD_1], DebitCard_2 и CreditCard_3.",
        {
            "[CARD_1]": "**** 1234",
            "DebitCard_2": "** ** 4321",
            "CreditCard_3": "4111111111111111",
            "[CARD_4]": "**** 5555",
        },
    )
    assert entities.card_masks == ("••••\u202f9876", "**** 1234", "** ** 4321")
    assert not entities.amounts


def test_sensitive_values_and_internal_tags_never_appear_in_briefing() -> None:
    original = (
        "Перевод не дошёл. 12 декабря списали 3 500 ₽ с карты **** 1234. "
        "Номер карты 4111 1111 1111 1111. Код из SMS 8910. "
        "Номер счёта 40817810099910004312. Почта aa@example.test, телефон +7 999 123 45 67."
    )
    prepared = PREPARE_TEXT.invoke({"text": original})
    result = build_l2_briefing(original, prepared.mask_map, [Chunk()])
    data = result.model_dump_json()
    for secret in ("4111", "8910", "40817810099910004312", "aa@example.test", "999 123", "[CARD_"):
        assert secret not in data
    assert result.entities.card_masks == ("**** 1234",)
    assert result.entities.dates == ("12 декабря",)
    assert result.entities.amounts[0].amount == Decimal("3500")
    assert result.reference is not None
    assert result.reference.chunk_id == "transfers-v1.0-4"
    assert all("https://example.test/guide" in s for s in (result.summary, result.draft))


def test_customer_example_uses_real_mask_and_cautious_description() -> None:
    result = build_l2_briefing(
        "Перевод не дошёл. 12 декабря отправил 3 500 ₽ с карты **** 1234. Деньги списали, получатель их не увидел.",
        {},
        [Chunk()],
    )
    assert "Деньги списали, получатель их не увидел." in result.summary
    assert "3 500 RUB" in result.summary
    assert "12 декабря" in result.summary
    assert "**** 1234" in result.summary
    assert "проверяет статус операции" in result.draft
    assert result.reference is not None


def test_without_retrieved_regulation_draft_is_neutral() -> None:
    result = build_l2_briefing("Перевод не дошёл.", {})
    assert result.reference is None
    for text in (result.summary, result.draft):
        assert "Регламент нужно уточнить" in text
        assert "https://" not in text
    assert "Для ответа необходимо уточнить детали" in result.draft


@pytest.mark.parametrize(
    ("current", "app_draft"),
    [
        ("После переустановки приложение не открывается.", True),
        ("По-прежнему не открывается.", True),
        ("Комиссия за перевод по-прежнему не вернулась.", False),
        ("Перевод по-прежнему не работает.", False),
    ],
)
def test_previous_reinstall_does_not_override_the_current_topic(
    current: str, app_draft: bool
) -> None:
    result = build_l2_briefing(
        current, {}, previous_attempts=("Переустановил приложение, работает.",)
    )
    assert ("модель устройства" in result.draft) is app_draft


def test_retrieval_order_selects_the_cited_regulation() -> None:
    first = Chunk(
        chunk_id="faq-v1.0-2-2",
        section="Переводы и платежи / Деньги списались, но перевод не дошёл. Что делать?",
        source_url=HttpUrl("https://example.test/faq"),
        text="Переводы и платежи\n\nДеньги списались, но перевод не дошёл. Что делать?\n\nПроверьте статус перевода.",
    )
    second = Chunk(version="0.9")
    result = build_l2_briefing("Перевод не дошёл.", {}, [first, second])
    assert result.reference is not None
    assert result.reference.chunk_id == first.chunk_id
    assert "https://example.test/faq" in result.draft
    assert "Проверьте статус перевода." in result.draft


def test_does_not_pair_amounts_dates_and_cards_without_evidence() -> None:
    result = build_l2_briefing("3 000 ₽ и 1 200 ₽, 2 мая или 5 мая, **** 1234 или **** 9900.", {})
    assert result.summary.splitlines()[1:4] == [
        "Суммы — 3 000 RUB, 1 200 RUB.",
        "Даты — 2 мая, 5 мая.",
        "Карты — **** 1234, **** 9900.",
    ]


@pytest.mark.parametrize(
    "text",
    [
        "Перевод вчера не дошёл, но сейчас дошёл.",
        "Если перевод не дошёл, сколько обычно ждать?",
        "Не согласен с комиссией, но оспаривать сам перевод не хочу.",
    ],
)
def test_summary_preserves_conditions_corrections_and_unrecognized_topics(text: str) -> None:
    result = build_l2_briefing(text, {}, [Chunk()])
    assert result.summary.startswith(f"Со слов клиента — «{text}»")
    assert "получатель пока не увидел" not in result.draft


def test_long_summary_marks_omission_and_preserves_latest_clarification() -> None:
    text = (
        "Перевод не дошёл. "
        + "Проверял историю операции. " * 120
        + "Уточнение: деньги уже зачислены."
    )
    result = build_l2_briefing(text, {})
    assert "Со слов клиента — «Перевод не дошёл." in result.summary
    assert r"\[…\]" in result.summary
    assert "Уточнение: деньги уже зачислены." in result.summary
    assert len(result.summary.splitlines()[0]) <= 750


def test_version_and_rate_are_not_dates_but_explicit_dates_are_preserved() -> None:
    entities = extract_entities(
        "Версия приложения 2.10. Ставка 02.10%. Дата списания 12.12.2026.", {}
    )
    assert entities.dates == ("12.12.2026",)
    assert not entities.amounts


@pytest.mark.parametrize(
    ("text", "low", "high"),
    [
        ("Сумма от 1 000 до 2 000 ₽", 1000, 2000),
        ("Два перевода: 1000–2000 ₽", 1000, 2000),
        ("Обычно 1–2 тыс. руб.", 1000, 2000),
        ("От 1 ₽ до 2 тыс. ₽", 1, 2000),
        ("От 1 до 2 тыс. ₽", 1000, 2000),
    ],
)
def test_money_range_is_not_a_single_amount(text: str, low: int, high: int) -> None:
    result = build_l2_briefing(text, {})
    assert not result.entities.amounts
    (value,) = result.entities.amount_ranges
    assert (value.low, value.high, value.currency) == (low, high, "RUB")
    assert "Диапазоны сумм" in result.summary


def test_currencyless_money_remains_currencyless_and_dates_unchanged() -> None:
    result = build_l2_briefing(
        "Перевёл 3500 12 декабря. Получателю ничего не пришло.", {}, [Chunk()]
    )
    (money,) = result.entities.amounts
    assert money.amount == 3500
    assert money.currency is None
    assert result.entities.dates == ("12 декабря",)
    assert "валюта не указана" in result.summary
    assert result.reference is None


def test_prepared_operator_text_is_reused_and_tag_is_replaced_only_with_mask() -> None:
    result = build_l2_briefing(
        "Этот сырой текст нельзя копировать 4111111111111111",
        {"[CARD_1]": "**** 1234", "[CARD_2]": "4111111111111111"},
        text_l2="Списание с [CARD_1]. Вторая карта [CARD_2].",
    )
    assert result.entities.card_masks == ("**** 1234",)
    assert "Списание с **** 1234" in result.summary
    assert "[CARD_" not in result.summary and "4111111111111111" not in result.summary
    assert "сырой текст" not in result.summary


def test_accepts_mask_with_cyrillic_x() -> None:
    assert extract_entities("Карта ХХХХ 1234.", {}).card_masks == ("ХХХХ 1234",)


def test_excerpt_does_not_repeat_a_full_number_with_a_typo() -> None:
    # Без контекста и валидной контрольной цифры исходный маскировщик пропускает номер.
    original = "Вот реквизиты 4111 1111 1111 1112, перевод на 350 ₽ не дошёл."
    assert "4111" in PREPARE_TEXT.invoke({"text": original}).text_l2
    result = build_l2_briefing(original, {})
    assert "4111" not in result.model_dump_json()
    assert "350 ₽" in result.summary


@pytest.mark.parametrize(
    ("text", "phone"),
    [
        ("Телефон 89991234567. Перевод не дошёл.", "89991234567"),
        ("Перезвоните по номеру 9991234567.", "9991234567"),
        ("Перевод не дошёл. 79991234567 для связи.", "79991234567"),
    ],
)
def test_excerpt_hides_compact_phone_numbers(text: str, phone: str) -> None:
    result = build_l2_briefing(text, {})
    assert phone not in result.model_dump_json()
    assert "телефон скрыт" in result.summary


def test_currencyless_money_preserves_scale_and_ignores_message_counts() -> None:
    entities = extract_entities("Отправил 5 сообщений в поддержку. Списали 1,5 тысячи.", {})
    (money,) = entities.amounts
    assert money.amount == 1500
    assert money.currency is None


def test_version_number_with_three_parts_is_not_a_date() -> None:
    entities = extract_entities("Версия от 2.10.2026. Списали 12.10.2026.", {})
    assert entities.dates == ("12.10.2026",)


def test_user_markup_is_quoted_without_embedded_links() -> None:
    result = build_l2_briefing("Вот скрин ![отчёт](https://example.test/a.png)", {}, [Chunk()])
    assert r"!\[отчёт\]" in result.summary
    assert "ссылка из сообщения скрыта" in result.summary
    assert "https://example.test/a.png" not in result.summary


def test_statement_request_quotes_retrieved_faq_answer() -> None:
    candidate = Chunk(
        chunk_id="faq-v1.0-5-3",
        product="dbo_tech",
        section="ДБО и техподдержка / Как заказать выписку по счёту?",
        text=(
            "ДБО и техподдержка\n\nКак заказать выписку по счёту?\n\n"
            "В приложении: раздел «Счета» → «Выписки и справки» → выберите период и формат."
        ),
    )
    result = build_l2_briefing("Где взять выписку по счёту?", {}, [candidate])
    assert result.reference is not None
    assert result.reference.chunk_id == "faq-v1.0-5-3"
    assert "В приложении: раздел «Счета»" in result.draft
    assert "Регламент — [" in result.draft
