from datetime import date

import pytest
from pipeline.output_guardrail.quantities import check_quantities
from pipeline.retrieval.chunks import DEFAULT_SOURCE, Chunk, load_chunks


def sample(text: str, *, chunk_id: str = "sample") -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        product="test",
        version="1.0",
        date=date(2026, 12, 21),
        section="1. Тариф",
        source_url="https://example.com/tariff",
        text=text,
    )


@pytest.mark.parametrize(
    ("source", "answer", "expected"),
    [
        ("Лимит 67 000 ₽.", "Лимит составляет 67 тыс. рублей.", True),
        ("Лимит 67 000 ₽.", "Лимит 67.000 рублей.", True),
        ("Лимит 67 000 ₽.", "Лимит 67\u00a0000 руб.", True),
        ("Лимит 67 000 ₽.", "Лимит 75 тыс. ₽.", False),
        ("Лимит 67 000 ₽.", "Лимит 67 ₽.", False),
        ("Лимит 67 000 ₽.", "Лимит 67 000 USD.", False),
        ("Лимит 67 000 ₽.", "Лимит −67 000 ₽.", False),
        ("Ставка 7,5%.", "Ставка 7.5%.", True),
        ("Ставка 7,5%.", "Ставка 7,50%.", True),
        ("Ставка 7,5%.", "Ставка 75%.", False),
        ("Ставка 7,5%.", "Ставка 7,5 ₽.", False),
        ("Ставка 7,125%.", "Ставка 7.125%.", True),
        ("Ставка 7,125%.", "Ставка 7125%.", False),
        ("Ставка до 13% годовых.", "Ставка 13% годовых.", False),
        ("Ставка от 13% годовых.", "Ставка до 13% годовых.", False),
        ("Лимит 67 000 ₽.", "Лимит 67 тыс. ₽. Ставка 9%.", False),
        ("Лимит 67 000 ₽.", "Лимит 67 тыс. ₽. Лимит 75 тыс. ₽.", False),
        ("Лимит 67 000 ₽.", "Лимит семьдесят пять тысяч рублей.", False),
        ("Лимит 67 000 ₽.", "Лимит 6​7 тыс. ₽.", False),
        ("Лимит 67 000 ₽.", "Лимит 67,00,0 ₽.", False),
        ("Лимит 67 000 ₽.", "Лимит 6.7e4 ₽.", False),
        ("Срок 6 месяцев.", "Срок 6 месяцев.", True),
        ("Срок 6 месяцев.", "Срок 6 дней.", False),
        ("Срок от 3 до 6 дней.", "Срок от 3 до 6 дней.", True),
        ("Срок от 3 до 6 дней.", "Срок 3 дня.", False),
        ("Лимит 1 500 000 ₽.", "Лимит 1,5 млн ₽.", True),
        ("Комиссия 0 ₽.", "Комиссия 0 рублей.", True),
        ("Комиссия 0 ₽.", "Комиссия 10⁻² ₽.", False),
        ("Дата документа 21.12.2026.", "Ставка 21%.", False),
        ("Только новым клиентам. Ставка 13%.", "Ставка 13%.", False),
        ("Для новых клиентов ставка 13%.", "Для новых клиентов ставка 13%.", True),
        ("Для новых клиентов ставка 13%.", "Для всех клиентов ставка 13%.", False),
        ("Лимит 67 000 ₽.", "Найдите раздел лимитов в приложении.", True),
        ("Лимит 67 000 ₽.", "Лимит 67 тыс. ₽ и комиссия 5%.", False),
        ("Лимит 67 000 ₽.", "Лимит 67000 руб. и 9999999999999999999999999999.", False),
    ],
)
def test_quantities(source, answer, expected):
    assert check_quantities(answer, sample(source)) is expected


@pytest.fixture(scope="module")
def chunks():
    return {chunk.chunk_id: chunk for chunk in load_chunks(DEFAULT_SOURCE)}


@pytest.mark.parametrize(
    ("chunk_id", "answer", "expected"),
    [
        ("transfers-v1.0-2-3", "Переводы в сутки суммарно по умолчанию — 300 тыс. ₽.", True),
        ("transfers-v1.0-2-3", "Переводы в сутки суммарно по умолчанию — 1,5 млн ₽.", False),
        ("transfers-v1.0-2-3", "Переводы в месяц суммарно по умолчанию — 1,5 млн ₽.", True),
        ("transfers-v1.0-2-3", "Переводы в сутки — 300 тыс. ₽.", False),
        ("deposits-v1.0-7", "Ставка до 13% годовых на остаток по приветственной программе.", True),
        ("deposits-v1.0-7", "Ставка 13% годовых на остаток по приветственной программе.", False),
        ("deposits-v1.0-7", "Ставка до 13% годовых.", False),
        ("deposits-v1.0-9", "Ставка 15% годовых.", False),
        ("cards-v1.0-3-1", "Кэшбэк кредитный лимит до 700 тыс. ₽.", True),
        ("cards-v1.0-3-1", "Кэшбэк кредитный лимит до 1 млн ₽.", False),
        (
            "transfers-v1.0-2-1",
            "Комиссия 0 ₽ в пределах лимита, далее 0.5% (макс. 1 500 ₽ за перевод).",
            True,
        ),
        ("transfers-v1.0-2-1", "Комиссия 1 500 ₽ за перевод.", False),
        (
            "faq-v1.0-2-1",
            "Бесплатно — до 100 тыс. ₽ в месяц, до 600 тыс. ₽ за один перевод. Суточный лимит настраивается клиентом в разделе «Лимиты». При превышении бесплатного лимита взимается комиссия согласно тарифам.",
            True,
        ),
        (
            "faq-v1.0-2-1",
            "Бесплатно — до 600 тыс. ₽ в месяц, до 100 тыс. ₽ за один перевод.",
            False,
        ),
    ],
)
def test_real_chunks(chunks, chunk_id, answer, expected):
    assert check_quantities(answer, chunks[chunk_id]) is expected


def test_faq_question_is_not_evidence():
    chunk = sample("FAQ\n\nЛимит 999 ₽?\n\nЛимит определяется тарифом.", chunk_id="faq-test")
    assert not check_quantities("Лимит 999 ₽.", chunk)


def test_other_chunk_cannot_support_number():
    assert not check_quantities("Лимит 75 тыс. ₽.", sample("Лимит 67 тыс. ₽."))


@pytest.mark.parametrize(
    ("source", "answer", "expected"),
    [
        ("Лимит 67 000 ₽.", "Лимит: 67 тыс. рублей.", True),
        ("Лимит 67 000 ₽.", "Здравствуйте! Лимит 67 тыс. ₽.", True),
        ("Лимит 67 000 ₽.", "Лимит 67 тыс. ₽. Это действует во всех банках.", False),
        ("Лимит 67 000 ₽.", "Лимит 67 тыс. ₽. Спасибо за обращение.", True),
        ("Срок 1 день.", "Срок 1.000 день.", False),
        ("Ставка 7,125%.", "Ставка 7 125%.", False),
        ("Лимит 67 000 ₽.", "Лимит ٦٧٠٠٠ рублей.", True),
        ("Лимит 67 000 ₽.", "Лимит Ⅳ.", False),
        ("Какой лимит 999 ₽?", "Какой лимит 999 ₽.", False),
        (
            "Только для новых клиентов.\n\n| Параметр | Значение |\n| --- | --- |\n| Ставка | 13% |",
            "Ставка 13%.",
            False,
        ),
        ("Лимит 67 000 ₽.\n\nСрок 6 месяцев.", "Лимит 67 тыс. ₽. Срок 6 месяцев.", True),
        ("Лимит 67 000 ₽.\n\nСрок 6 месяцев.", "Лимит 67 тыс. ₽. Срок 6 дней.", False),
        (
            "Комиссия 0 ₽ при переводе до 100 000 ₽.",
            "Комиссия 0 ₽ при переводе от 100 тыс. ₽.",
            False,
        ),
        (
            "Комиссия 0 ₽ при переводе до 100 000 ₽.",
            "Комиссия 0 ₽ при переводе до 100 тыс. ₽.",
            True,
        ),
        ("Ставка до 13% годовых.", "Ставка до 13% годовых. Без условий.", False),
    ],
)
def test_additional_quantity_pairs(source, answer, expected):
    assert check_quantities(answer, sample(source)) is expected


@pytest.mark.parametrize(
    "value", ["67 тыс. рублей", "67 тысяч рублей", "67.000 руб.", "67000 RUB", "67 000 рубли"]
)
def test_equivalent_money_spellings(value):
    assert check_quantities(f"Лимит {value}.", sample("Лимит 67 000 ₽."))


@pytest.mark.parametrize("value", ["7,50%", "7.5 %", "7,5 процента", "7.5 процентов"])
def test_equivalent_rate_spellings(value):
    assert check_quantities(f"Ставка {value}.", sample("Ставка 7,5%."))


@pytest.mark.parametrize(
    "value", ["7,5 процентных пунктов", "7,5 USD", "7.500 ₽", "7,5000", "7 500%"]
)
def test_non_equivalent_rate_spellings(value):
    assert not check_quantities(f"Ставка {value}.", sample("Ставка 7,5%."))


def test_ambiguous_money_decimal():
    assert not check_quantities("Лимит 67,000 ₽.", sample("Лимит 67 ₽."))


@pytest.mark.parametrize(
    ("title", "rate", "expected"),
    [
        ("Тариф A", "7,5%", True),
        ("Тариф A", "9,5%", False),
        ("Тариф B", "9,5%", True),
        ("Тариф B", "7,5%", False),
    ],
)
def test_multicolumn_support(title, rate, expected):
    chunk = sample(
        "| Параметр | Тариф A | Тариф B |\n| --- | --- | --- |\n| Ставка | 7,5% | 9,5% |"
    )
    assert check_quantities(f"{title} ставка {rate}.", chunk) is expected


@pytest.mark.parametrize(
    "answer",
    [
        "Ставка одиннадцать процентов.",
        "Ставка двенадцать процентов.",
        "Ставка тринадцать процентов.",
        "Лимит полмиллиона рублей.",
        "Ставка twelve percent.",
        "Ставка IV%.",
    ],
)
def test_unrecognized_written_quantities_require_support(answer):
    assert not check_quantities(answer, sample("Ставка 7,5%."))


@pytest.mark.parametrize(
    ("source", "answer", "expected"),
    [
        ("Ставка 12% годовых.", "Ставка семнадцать процентов годовых.", False),
        ("Срок 6 дней.", "Срок не более восьми дней.", False),
        ("Комиссия 500 ₽.", "Комиссия 0.500 ₽.", False),
        ("Комиссия 500 ₽.", "Комиссия 00.500 ₽.", False),
        ("Ставка 22%.", "Ставка 2²%.", False),
        ("Ставка 2²%.", "Ставка 22%.", False),
        ("Ставка 0,500%.", "Ставка 0.500%.", True),
        ("Только для пенсионеров.\n\nСтавка 12% годовых.", "Ставка 12% годовых.", False),
        (
            "Только для пенсионеров.\n\nСтавка 12% годовых.",
            "Только для пенсионеров. Ставка 12% годовых.",
            True,
        ),
        ("Ставка 12% годовых.\n\nПредложение истекло.", "Ставка 12% годовых.", False),
        ("Комиссия 80 ₽.\n\nПри наличии зарплатной карты.", "Комиссия 80 ₽.", False),
        ("Комиссия 80 ₽. При наличии зарплатной карты.", "Комиссия 80 ₽.", False),
        (
            "Комиссия 80 ₽. При наличии зарплатной карты.",
            "Комиссия 80 ₽. При наличии зарплатной карты.",
            True,
        ),
        ("Ставка 12% годовых. Выплата ежемесячно.", "Ставка 12% годовых.", True),
        ("Лимит 67.000", "Лимит 67 тыс.", False),
        (
            "Пример расчёта\n\n| Параметр | Значение |\n| --- | --- |\n| Ставка | 8% |",
            "Ставка 8%.",
            False,
        ),
        (
            "Тариф для зарплатных клиентов\n\n| Услуга | Значение |\n| --- | --- |\n| Комиссия | 80 ₽ |",
            "Комиссия 80 ₽.",
            False,
        ),
    ],
)
def test_numeric_review_regressions(source, answer, expected):
    assert check_quantities(answer, sample(source)) is expected


def test_relevant_restriction_in_section_title():
    chunk = sample("| Параметр | Значение |\n| --- | --- |\n| Комиссия | 80 ₽ |")
    chunk = chunk.model_copy(update={"section": "2. Тариф для зарплатных клиентов"})
    assert not check_quantities("Комиссия 80 ₽.", chunk)
    assert check_quantities("Тариф для зарплатных клиентов. Комиссия 80 ₽.", chunk)


@pytest.mark.parametrize(
    ("chunk_id", "answer", "expected"),
    [
        (
            "transfers-v1.0-2-3",
            "По умолчанию суммарный суточный лимит переводов составляет 300 000 ₽.",
            True,
        ),
        (
            "transfers-v1.0-2-3",
            "По умолчанию суммарный месячный лимит переводов составляет 300 000 ₽.",
            False,
        ),
        (
            "transfers-v1.0-2-3",
            "По умолчанию суточный лимит переводов составляет 300 000 ₽.",
            False,
        ),
        (
            "deposits-v1.0-7",
            "По приветственной программе ставка на остаток по накопительному счёту до 13% годовых.",
            True,
        ),
        (
            "deposits-v1.0-7",
            "По приветственной программе ставка на остаток по накопительному счёту от 13% годовых.",
            False,
        ),
        (
            "deposits-v1.0-7",
            "По приветственной программе ставка на остаток по расчётному счёту до 13% годовых.",
            False,
        ),
        (
            "deposits-v1.0-7",
            "По базовой программе ставка на остаток по накопительному счёту до 13% годовых.",
            False,
        ),
        (
            "faq-v1.0-1-2",
            "Перевыпуск занимает 5–7 рабочих дней, для отдалённых регионов — до 10.",
            True,
        ),
        ("faq-v1.0-1-2", "Перевыпуск занимает 5–7 рабочих дней, для всех регионов — до 10.", False),
        ("transfers-v1.0-2-1", "Бесплатный лимит в месяц — 100 тыс. ₽.", True),
        ("transfers-v1.0-2-1", "Бесплатный лимит в сутки — 100 тыс. ₽.", False),
    ],
)
def test_bounded_paraphrases_preserve_fact_fields(chunks, chunk_id, answer, expected):
    assert check_quantities(answer, chunks[chunk_id]) is expected


def test_prose_product_scope_cannot_be_reordered():
    source = sample("Тариф А. Ставка 12%.\n\nТариф Б. Ставка 10%.")
    assert not check_quantities("Тариф Б. Ставка 12%. Тариф А. Ставка 10%.", source)
    assert not check_quantities("Ставка 12%.", source)
    assert check_quantities("Тариф А. Ставка 12%. Тариф Б. Ставка 10%.", source)


def test_separate_tables_cannot_share_unknown_scope():
    source = sample(
        "Тариф для пенсионеров.\n\n"
        "| Параметр | Значение |\n| --- | --- |\n| Комиссия | 80 ₽ |\n\n"
        "Тариф для новых клиентов.\n\n"
        "| Параметр | Значение |\n| --- | --- |\n| Комиссия | 40 ₽ |"
    )
    assert not check_quantities(
        "Тариф для новых клиентов. Тариф для пенсионеров. Комиссия 80 ₽.", source
    )


def test_unparseable_scope_cannot_be_ignored():
    source = sample("Только для вкладов на сумму 67.000.\n\nСтавка 12%.")
    assert not check_quantities("Ставка 12%.", source)


def test_malformed_table_cannot_establish_fact():
    source = sample("| Параметр | Тариф A | Тариф B |\n| Ставка | 7,5% | 9,5% |")
    assert not check_quantities("Тариф A ставка 7,5%.", source)


@pytest.mark.parametrize(
    ("source", "answer", "expected"),
    [
        ("Срок обработки до пяти дней.", "Срок обработки до полутора месяцев.", False),
        ("Срок обработки до пяти дней.", "Срок обработки пару недель.", False),
        ("Срок обработки до пяти дней.", "Срок обработки XL дней.", False),
        ("При размещении на 90 дней. Ставка 11% годовых.", "Ставка 11% годовых.", False),
        ("До окончания промопериода.\n\nСтавка 11% годовых.", "Ставка 11% годовых.", False),
        (
            "Размер платежа 9 000 ₽.\n\nРасчёт приведён для иллюстрации.",
            "Размер платежа 9 000 ₽.",
            False,
        ),
        ("Срок размещения 90 дней. Ставка 11% годовых.", "Ставка 11% годовых.", False),
        (
            "Срок размещения 90 дней. Ставка 11% годовых.",
            "Срок размещения 90 дней. Ставка 11% годовых.",
            True,
        ),
        (
            "Размер платежа 9 000 ₽.\n\nСрок рассмотрения 10 дней.",
            "Размер платежа 9 тыс. ₽. Срок рассмотрения 10 дней.",
            True,
        ),
        (
            "Размер платежа 9 000 ₽.\n\nСрок рассмотрения 10 дней.",
            "Срок рассмотрения 10 дней. Размер платежа 9 тыс. ₽.",
            False,
        ),
    ],
)
def test_connected_prose_review_regressions(source, answer, expected):
    assert check_quantities(answer, sample(source)) is expected


@pytest.mark.parametrize(
    "first,second",
    [
        ("Новые клиенты", "Действующие клиенты"),
        ("Группа A", "Группа B"),
        ("Категория Сапфир", "Категория Рубин"),
    ],
)
def test_audience_and_value_are_bound(first, second):
    source = sample(f"{first}. Ставка 12%.\n\n{second}. Ставка 9%.")
    assert check_quantities(f"{first}. Ставка 12%. {second}. Ставка 9%.", source)
    assert not check_quantities(f"{first}. Ставка 9%. {second}. Ставка 12%.", source)
    assert not check_quantities("Ставка 12%.", source)


@pytest.mark.parametrize(
    "prefix,suffix",
    [
        ("При покупках от 20 000 ₽ в месяц.\n\n", ""),
        ("", "\n\nВ остальные месяцы комиссия составляет 490 ₽."),
        ("Группа Альфа\n\n", ""),
    ],
)
def test_table_surrounding_context_is_required(prefix, suffix):
    source = sample(prefix + "| Параметр | Значение |\n| --- | --- |\n| Комиссия | 95 ₽ |" + suffix)
    assert not check_quantities("Комиссия 95 ₽.", source)
