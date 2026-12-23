import re
from calendar import monthrange
from collections.abc import Mapping
from decimal import Decimal

from pipeline.agent_intake.tools import (
    GROUPED_CARD_NUMBER,
    HORIZONTAL_SPACE,
    PREPARE_TEXT,
    REDACTION_PATTERN,
)
from pydantic import BaseModel

_NUMBER = r"(?:\d{1,3}(?:\.\d{3})+,[0-9]{1,2}|(?:\d{1,3}(?:[ \u00a0\u2007\u2009\u202f]\d{3})+|\d+)(?:[.,]\d{1,2})?)"
_RUB = r"₽|rub\b|руб(?:\.|л(?:ь|я|ей|ями|ям|ях)\b|\b)|р\."
_USD = r"\$|usd\b|доллар(?:а|ов)?\b"
_EUR = r"€|eur\b|евро\b"
_CURRENCY = rf"(?:{_RUB}|{_USD}|{_EUR})"
_SCALE = r"тыс(?:\.|яч[аи]?\b|\b)|млн\.?"
_SPACE = HORIZONTAL_SPACE
_MONEY = re.compile(
    rf"(?<![\w.,*•])(?P<number>[+−-]?{_NUMBER}){_SPACE}*"
    rf"(?:(?P<scale>{_SCALE}){_SPACE}*)?(?P<currency>{_CURRENCY})",
    re.IGNORECASE,
)
_MONEY_RANGE = re.compile(
    rf"(?<![\w.,*•])(?:(?P<from>от){_SPACE}+)?"
    rf"(?P<low>{_NUMBER}){_SPACE}*(?:(?P<low_scale>{_SCALE}){_SPACE}*)?"
    rf"(?:(?P<low_currency>{_CURRENCY}){_SPACE}*)?"
    rf"(?:(?(from)до\b|[-–—−])){_SPACE}*"
    rf"(?P<high>{_NUMBER}){_SPACE}*(?:(?P<high_scale>{_SCALE}){_SPACE}*)?"
    rf"(?P<currency>{_CURRENCY})",
    re.IGNORECASE,
)
_AMOUNT_WITHOUT_CURRENCY = re.compile(
    rf"\b(?:сумма|списали|вернули|перев[её]л[аи]?){_SPACE}*[:=]?{_SPACE}+"
    rf"(?P<number>{_NUMBER})(?:{_SPACE}+(?P<scale>{_SCALE}))?"
    rf"(?![\w/%*•]|[.,]\d|{_SPACE}*(?:\d|%|[–—−-]|до\b))"
    rf"(?!{_SPACE}+(?:раз(?:а)?|попыт\w*|сообщени\w*|операци\w*|платеж\w*|тыс\w*|млн)\b)",
    re.IGNORECASE,
)
_MONTHS = (
    "января",
    "февраля",
    "марта",
    "апреля",
    "мая",
    "июня",
    "июля",
    "августа",
    "сентября",
    "октября",
    "ноября",
    "декабря",
)
_DATE = re.compile(
    rf"(?<![\w./*•])(?:"
    rf"(?P<iso_year>\d{{4}})-(?P<iso_month>\d{{2}})-(?P<iso_day>\d{{2}})"
    rf"|(?P<day>\d{{1,2}})(?P<sep>[./])(?P<month>\d{{2}})"
    rf"(?:(?P=sep)(?P<year>\d{{4}}|\d{{2}}))?"
    rf"|(?P<words_day>\d{{1,2}}){HORIZONTAL_SPACE}+(?P<words_month>{'|'.join(_MONTHS)})"
    rf"(?:{HORIZONTAL_SPACE}+(?P<words_year>\d{{4}})(?!\d))?"
    rf"|(?P<relative>позавчера|вчера|сегодня|завтра)"
    rf")(?![\w/]|\.\d)",
    re.IGNORECASE,
)
_CARD_TAG = re.compile(r"\[CARD_[0-9]+\]|(?<!\w)(?:DebitCard|CreditCard)_[0-9]+(?!\w)")
_X_CARD_MASK = re.compile(rf"(?<![\w*•])(?:[xXхХ]{{4}}{_SPACE}*){{1,3}}[0-9]{{4}}(?![\w*•])")
_PERCENT_SUFFIX = re.compile(r"\s*%")
_OPERATION_ID = re.compile(
    r"\b(?:номер\s+(?:операции|транзакции|перевода)|"
    r"(?:операция|транзакция|перевод)\s*(?:№|#)|(?:operation|transaction)[ _-]?id\b)"
    r"\s*(?:[№#:=]\s*)?([a-z]{1,6}-[0-9]{3,12}|[0-9]{4,9})(?![\w/\-])"
    r"(?![.,][0-9]|[ \u00a0\u202f]+[0-9])",
    re.IGNORECASE,
)
_UNMASKED_IDENTIFIER = re.compile(rf"(?<![\w*•])(?:{GROUPED_CARD_NUMBER}|\d{{13,}}(?!\w))")
_COMPACT_PHONE = re.compile(
    rf"(?<![\w+*•])[78]\d{{10}}(?![\w\d]|{_SPACE}*{_CURRENCY})",
    re.IGNORECASE,
)
_NAMED_PHONE = re.compile(
    rf"(?P<label>\b(?:телефон\w*|номер мобильного|контактный номер|"
    rf"перезвоните(?:{_SPACE}+мне)?{_SPACE}+по{_SPACE}+номеру){_SPACE}*[:=]?{_SPACE}*)"
    r"(?:\+?[78])?\d{10}(?!\w)",
    re.IGNORECASE,
)
_VERSION_CUE = re.compile(r"\bверси[яиюей]\w*[^.!?\n]{0,40}$", re.IGNORECASE)
_DATE_CUE = re.compile(
    rf"\b(?:дата|от|до|на|за|списали|перев[её]л[аи]?|отправил[аи]?){_SPACE}*[:=]?{_SPACE}*$",
    re.IGNORECASE,
)
_PRODUCT = re.compile(
    r"(?P<cards>\b(?:карт(?:а|е|ой|у|ы|ам|ами|ах)?|кредитк\w*|дебетов\w*\s+карт\w*)\b)"
    r"|(?P<deposits>\b(?:вклад\w*|депозит\w*|накопительн\w*\s+сч[её]т\w*)\b)"
    r"|(?P<credits>\b(?:кредит\w*(?!\w)(?!\s+карт)|ипотек\w*|за[её]м\w*|займ\w*)\b)"
    r"|(?P<payments_transfers>\b(?:перевод\w*|сбп|плат[её]ж\w*)\b)"
    r"|(?P<dbo_tech>\b(?:приложени\w*|интернет[- ]банк\w*|мобильн\w*\s+банк\w*)\b)"
    r"|(?P<account_info>\b(?:выписк\w*|баланс\w*|сч[её]т\w*)\b)",
    re.IGNORECASE,
)


class Money(BaseModel):
    amount: Decimal
    currency: str | None


class MoneyRange(BaseModel):
    low: Decimal
    high: Decimal
    currency: str


class L2Entities(BaseModel):
    amounts: tuple[Money, ...]
    amount_ranges: tuple[MoneyRange, ...] = ()
    dates: tuple[str, ...]
    products: tuple[str, ...]
    card_masks: tuple[str, ...]
    operation_ids: tuple[str, ...] = ()


def _is_card_mask(value: str) -> bool:
    match = REDACTION_PATTERN.fullmatch(value)
    return bool((match and match.lastgroup == "CARD") or _X_CARD_MASK.fullmatch(value))


def _card_masks(text: str, mask_map: Mapping[str, str]) -> tuple[str, ...]:
    masks = {
        m.start(): m.group() for m in REDACTION_PATTERN.finditer(text) if m.lastgroup == "CARD"
    }
    masks.update((match.start(), match.group()) for match in _X_CARD_MASK.finditer(text))
    for tag in _CARD_TAG.finditer(text):
        value = mask_map.get(tag.group())
        if value is not None and _is_card_mask(value):
            masks[tag.start()] = value
    return tuple(dict.fromkeys(masks[pos] for pos in sorted(masks)))


def _read_number(raw: str, scale: str | None = None) -> Decimal | None:
    number = "".join(raw.split()).replace("−", "-")
    if "." in number and "," in number:
        number = number.replace(".", "")
    number = number.replace(",", ".")
    # Длинные последовательности цифр скорее являются реквизитами, чем суммой.
    if len(number.partition(".")[0].lstrip("+-")) > 12:
        return None
    amount = Decimal(number)
    if scale:
        amount *= 1000 if scale.lower().startswith("тыс") else 1_000_000
    return amount


def _currency(raw: str) -> str:
    if re.fullmatch(_RUB, raw, re.IGNORECASE):
        return "RUB"
    return "USD" if re.fullmatch(_USD, raw, re.IGNORECASE) else "EUR"


def _money_ranges(text: str) -> tuple[MoneyRange, ...]:
    result = []
    for match in _MONEY_RANGE.finditer(text):
        code = _currency(match["currency"])
        if match["low_currency"] and _currency(match["low_currency"]) != code:
            continue
        # Общий множитель в «от 1 до 2 тыс. руб.» и «1–2 тыс. руб.».
        # С явно указанной валютой слева сохраняем отдельный масштаб левой границы.
        low_scale = match["low_scale"] or (
            match["high_scale"] if not match["low_currency"] else None
        )
        low = _read_number(match["low"], low_scale)
        high = _read_number(match["high"], match["high_scale"])
        if low is not None and high is not None and low <= high:
            result.append(MoneyRange(low=low, high=high, currency=code))
    return tuple(result)


def _valid_date(match: re.Match[str]) -> bool:
    if match["relative"]:
        return True
    if match["iso_year"]:
        year, month, day = int(match["iso_year"]), int(match["iso_month"]), int(match["iso_day"])
    elif match["words_month"]:
        year = int(match["words_year"] or 2000)
        month = _MONTHS.index(match["words_month"].lower()) + 1
        day = int(match["words_day"])
    else:
        year, month, day = int(match["year"] or 2000), int(match["month"]), int(match["day"])
        if match["year"] and len(match["year"]) == 2:
            year += 2000  # Только для проверки дня месяца, запись года сохраняется буквально.
    return 1 <= year <= 9999 and 1 <= month <= 12 and 1 <= day <= monthrange(year, month)[1]


def extract_entities(text_raw: str, mask_map: Mapping[str, str]) -> L2Entities:
    """Извлекает факты без вывода исходных реквизитов и средств аутентификации."""
    return extract_prepared_entities(PREPARE_TEXT.invoke({"text": text_raw}).text_l2, mask_map)


def redact_residual_numbers(text: str) -> str:
    text = _NAMED_PHONE.sub(r"\g<label>[телефон скрыт]", text)
    text = _COMPACT_PHONE.sub("[телефон скрыт]", text)
    return _UNMASKED_IDENTIFIER.sub("[длинный номер скрыт]", text)


def restore_card_masks(text_l2: str, mask_map: Mapping[str, str]) -> str:
    def replace(match: re.Match[str]) -> str:
        value = mask_map.get(match.group())
        return value if value is not None and _is_card_mask(value) else "[маска карты скрыта]"

    return _CARD_TAG.sub(replace, redact_residual_numbers(text_l2))


def extract_prepared_entities(text_l2: str, mask_map: Mapping[str, str]) -> L2Entities:
    """Использует только доверенный text_l2 из шага маскирования."""
    text_l2 = redact_residual_numbers(text_l2)
    cards = _card_masks(text_l2, mask_map)
    safe = REDACTION_PATTERN.sub(
        lambda match: " " if match.lastgroup == "CARD" else match.group(), text_l2
    )
    safe = _CARD_TAG.sub(" ", safe)
    safe = _X_CARD_MASK.sub(" ", safe)
    operation_ids = tuple(dict.fromkeys(match[1] for match in _OPERATION_ID.finditer(safe)))
    safe = _OPERATION_ID.sub(lambda match: " " * len(match.group()), safe)
    amount_ranges = _money_ranges(safe)
    # Даже неоднозначный диапазон не превращаем в одиночную сумму.
    safe = _MONEY_RANGE.sub(lambda m: " " * len(m.group()), safe)
    amounts = [
        (match.start(), Money(amount=number, currency=_currency(match["currency"])))
        for match in _MONEY.finditer(safe)
        if (number := _read_number(match["number"], match["scale"])) is not None
    ]
    date_text = _MONEY.sub(lambda m: " " * len(m.group()), safe)
    date_matches = [
        match
        for match in _DATE.finditer(date_text)
        if _valid_date(match)
        and not _PERCENT_SUFFIX.match(date_text, match.end())
        and not (
            (match["day"] or match["iso_year"])
            and _VERSION_CUE.search(date_text[max(0, match.start() - 48) : match.start()])
        )
        and (
            not match["day"]
            or match["year"]
            or _DATE_CUE.search(date_text[max(0, match.start() - 32) : match.start()])
        )
    ]
    parts = []
    start = 0
    for match in date_matches:
        parts.extend((date_text[start : match.start()], " " * len(match.group())))
        start = match.end()
    numeric_text = "".join(parts) + date_text[start:]
    amounts.extend(
        (match.start("number"), Money(amount=number, currency=None))
        for match in _AMOUNT_WITHOUT_CURRENCY.finditer(numeric_text)
        if (number := _read_number(match["number"], match["scale"])) is not None
    )
    dates = tuple(dict.fromkeys(match.group() for match in date_matches))
    products = tuple(dict.fromkeys(m.lastgroup for m in _PRODUCT.finditer(safe) if m.lastgroup))
    return L2Entities(
        amounts=tuple(value for _, value in sorted(amounts, key=lambda item: item[0])),
        amount_ranges=amount_ranges,
        dates=dates,
        products=products,
        card_masks=cards,
        operation_ids=operation_ids,
    )
