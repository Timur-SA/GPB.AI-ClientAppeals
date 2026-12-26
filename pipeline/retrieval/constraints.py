"""Conservative vetoes for explicit quantitative requirements in a question."""

import re

from .chunks import Chunk


def quantitative_constraints_enabled() -> bool:
    """Compatibility helper. Runtime vetoes cannot be disabled by environment."""
    return True


_TIME_UNITS = (
    r"секунд\w*",
    r"минут\w*",
    r"час(?:а|ов\w*|ы|у|е)?",
    r"(?:сут(?:ки|ок|ках|ками)|суточ\w*|день|дня|дней|дни|дневн\w*|ежедневн\w*)",
    r"недел\w*",
    r"декад\w*",
    r"(?:месяц\w*|месяч\w*|ежемесяч\w*)",
    r"квартал\w*",
    r"пол-?(?:год\w*|угод\w*|час\w*|месяц\w*)",
    r"(?:год\w*|лет|ежегод\w*)",
)
_UNIT = "(?:" + "|".join(_TIME_UNITS) + ")"
_DURATION_QUESTION = re.compile(
    rf"\b(?:како(?:й|в|ва|вы) (?:\w+ ){{0,2}}срок|как долго|сколько (?:времени|ждать|{_UNIT})"
    r"|сколько может длиться)\b"
)
_DURATION_VALUE = re.compile(
    rf"\b(?:\d+(?:[.,]\d+)?|один|одного|одну|два|двух|три|трех|несколько)\s+"
    rf"(?:рабоч\w* |календарн\w* )?{_UNIT}\b|\b(?:мгновенно|сразу|моментально)\b"
)
_COUNT_NOUN = r"(?:перевод\w*|операц\w*|платеж\w*|транзакц\w*|покуп\w*|раз(?:а)?)"
_COUNT_QUESTION = re.compile(
    rf"\b(?:числ[оауе]|количеств\w*|сколько)\s+"
    rf"(?:(?:бесплатн\w*|таких|отдельных|исходящих)\s+)?{_COUNT_NOUN}\b"
)
_COUNT_VALUE = re.compile(
    rf"(?<!за )\b\d+\s+{_COUNT_NOUN}\b|\b(?:числ[оауе]|количеств\w*)\s+{_COUNT_NOUN}"
    r"[^.\n]{0,40}(?:не ограничен\w*|до\s+\d+|\|\s*\d+)"
)
_LIMIT_QUESTION = re.compile(r"\bкако(?:й|в|вы) (?:\w+ ){0,3}лимит\w*\b")
_LIMIT_VALUE = re.compile(
    r"\b\d[\d \u00a0]*(?:[.,]\d+)?\s*(?:₽|руб\w*\b)|"
    r"\b(?:без ограничени\w*|не ограничен\w*)\b"
)
_PERIODS = tuple(re.compile(rf"\b{unit}\b") for unit in _TIME_UNITS)
_MULTI_PERIOD = re.compile(
    rf"\b(?:\d+|дв[ае]|двух|три|трех|четыре|пять|шесть|семь|восемь|девять|десять|несколько)"
    rf"\s+(?:(?:рабоч\w*|календарн\w*)\s+)?{_UNIT}\b"
)
# Monetary limits in the current public tariffs are denominated in RUB.
_FOREIGN_CURRENCY = re.compile(
    r"[$€¥£]|\b(?:доллар\w*|евро|юан\w*|тенге|фунт\w*|йен\w*|иен\w*|франк\w*|"
    r"лир\w*|дирхам\w*|рупи\w*|риал\w*|валют\w*|usd|eur|cny|kzt|gbp|jpy|chf|try|aed|"
    r"byn|inr|sar)\b|\b(?:белорусск\w*|иностранн\w*)\s+рубл\w*\b"
)
_NON_PUBLIC_LIMIT = re.compile(
    r"\b(?:у меня|остал\w*|остаток|"
    r"мо(?:й|я|е|и|его|ему|ей|им)\s+(?:(?:текущ\w*|действующ\w*|личн\w*)\s+)?"
    r"(?:лимит\w*|счет\w*|карт\w*|тариф\w*|договор\w*|вклад\w*)|"
    r"мне (?:установ\w*|назнач\w*|доступ\w*|одобр\w*)|"
    r"бизнес\w*|ип|ооо|юрлиц\w*|юридическ\w* лиц\w*|организаци\w*|компани\w*|"
    r"предпринимател\w*|детей|ребенк\w*|детск\w*|подростк\w*|преми\w*|vip|"
    r"(?:другого|другом|стороннего|стороннем|иного|ином) банк\w*|\w+банк[ае])\b"
)
# Scope qualifiers must be supported by the actual source. A generic
# public tariff cannot establish a special tariff or an alternative channel.
_LIMIT_SCOPE = tuple(
    re.compile(rf"\b(?:{pattern})\b")
    for pattern in (
        r"нерезидент\w*",
        r"самозанят\w*",
        r"зарплатн\w*",
        r"банкомат\w*",
        r"терминал\w*",
        r"кредитн\w*\s+карт\w*|кредитк\w*",
        r"дебетов\w*\s+карт\w*|дебетник\w*",
    )
)
_OPERATIONS = tuple(
    re.compile(pattern)
    for pattern in (
        r"\b(?:сняти\w*|сним\w*|снять)\s+наличн\w*\b",
        r"\b(?:перевод\w*|перевести|переводить|сбп)\b",
        r"\b(?:покупк\w*|оплат\w*\s+товар\w*)\b",
    )
)
_EXACT_RATE = re.compile(r"\b(?:точн\w*|конкретн\w*|фиксированн\w*)\s+(?:годов\w*\s+)?ставк\w*\b")
_RATE_VALUE = re.compile(r"(?<!\w)\d+(?:[.,]\d+)?\s*%")
_RATE_BOUND = re.compile(r"\b(?:до|от|максимум|минимум)\s*\d+(?:[.,]\d+)?\s*%")


_MIXED_SCRIPT = re.compile(r"[a-z][а-яё]|[а-яё][a-z]")
_SBP = re.compile(r"\b(?:сбп|систем\w* быстрых платежей)\b")
_FREE = re.compile(r"\b(?:бесплатн\w*|без комисси\w*)\b")
_TOTAL = re.compile(r"\b(?:суммарн\w*|общ\w*|всего|совокупн\w*)\b")
_SINGLE = re.compile(r"\b(?:1|один) перевод\b|\bразов\w*\b")


def _covers_limit(question: str, evidence: str, asks_count: bool, *, sbp_section: bool) -> bool:
    # A public retail tariff cannot establish a customer's balance, another
    # bank's policy or a business limit. A transfer *to* another bank is fine.
    if _NON_PUBLIC_LIMIT.search(question) or _FOREIGN_CURRENCY.search(question):
        return False
    if any(scope.search(question) and not scope.search(evidence) for scope in _LIMIT_SCOPE):
        return False
    value = _COUNT_VALUE if asks_count else _LIMIT_VALUE
    # A daily setting mentioned alongside a monthly allowance does not give
    # a daily amount. Match the period and value in the same sentence/table row.
    rows = re.split(r"[;\n]|[.!?](?:\s|$)", evidence)
    rows = [part for row in rows for part in re.split(r",\s+|\s+(?:а|но)\s+", row)]
    requested = {operation for operation in _OPERATIONS if operation.search(question)}
    documented = {operation for operation in _OPERATIONS if operation.search(evidence)}
    if requested and documented:
        # If a table covers several operations, never borrow a period or
        # value from another operation's row. A generic row in a single-
        # operation tariff inherits the scope of its section.
        if not requested <= documented:
            return False
        if len(documented) > 1:
            rows = [row for row in rows if all(operation.search(row) for operation in requested)]
            if not any(value.search(row) for row in rows):
                return False
    # Do not borrow values across clauses, even inside one table cell.
    # Only a dedicated SBP section may scope an otherwise generic row.
    if _SBP.search(question) and not sbp_section:
        rows = [row for row in rows if _SBP.search(row)]
    if _SBP.search(question) and not rows:
        return False
    if _TOTAL.search(question):
        # A combined request needs separate proofs. Until it can be split,
        # do not let either the free quota or one transfer stand for both.
        if _FREE.search(question) or _SINGLE.search(question):
            return False
        rows = [
            row
            for row in rows
            if _TOTAL.search(row)
            and not _FREE.search(row)
            and not _SINGLE.search(row)
            and not re.search(r"\bкомисси\w*\b", row)
        ]
    elif _FREE.search(question):
        rows = [row for row in rows if _FREE.search(row)]
    elif _SBP.search(question) and any(period.search(question) for period in _PERIODS):
        rows = [row for row in rows if not _FREE.search(row) and not _SINGLE.search(row)]
    if _SINGLE.search(question):
        rows = [row for row in rows if _SINGLE.search(row)]
    if (_SINGLE.search(question) or _TOTAL.search(question) or _FREE.search(question)) and not any(
        value.search(row) for row in rows
    ):
        return False
    for interval in _MULTI_PERIOD.finditer(question):
        phrase = interval.group()
        if phrase.split()[0] != "1" and not any(
            re.search(rf"\b{re.escape(phrase)}\b", row) and value.search(row) for row in rows
        ):
            return False
    for period in _PERIODS:
        if period.search(question) and not any(
            period.search(row) and value.search(row) for row in rows
        ):
            return False
    return True


def covers_quantitative_constraints(question: str, chunk: Chunk) -> bool:
    """Reject missing count, duration or explicit period; never establish support alone."""
    question = " ".join(question.casefold().replace("ё", "е").split())
    if _MIXED_SCRIPT.search(question):
        return False
    evidence = chunk.text.casefold().replace("ё", "е")
    # A repeated FAQ question is not evidence that the bank publishes the value.
    if chunk.chunk_id.startswith("faq-"):
        parts = evidence.split("\n\n", 2)
        if len(parts) == 3:
            evidence = parts[2]
    if _EXACT_RATE.search(question):
        # A range or upper bound cannot establish a precise rate. Demand
        # an explicit value and the requested term in the same row.
        intervals = list(_MULTI_PERIOD.finditer(question))
        if not any(
            _RATE_VALUE.search(row)
            and not _RATE_BOUND.search(row)
            and all(interval.group() in row for interval in intervals)
            for row in evidence.splitlines()
        ):
            return False
    asks_count = _COUNT_QUESTION.search(question) is not None
    if asks_count and not _COUNT_VALUE.search(evidence):
        return False
    if _DURATION_QUESTION.search(question) and not _DURATION_VALUE.search(evidence):
        return False
    if _LIMIT_QUESTION.search(question) and not (
        _LIMIT_VALUE.search(evidence) or _COUNT_VALUE.search(evidence)
    ):
        return False
    if asks_count or re.search(
        r"\b(?:лимит\w*|максимальн\w+ сумм\w*|сколько можно переводить|сколько можно перевести)\b",
        question,
    ):
        return _covers_limit(
            question,
            evidence,
            asks_count,
            sbp_section=bool(
                _SBP.search(chunk.section.casefold())
                or (
                    chunk.chunk_id.startswith("faq-")
                    and _SBP.search(chunk.text.casefold().partition("\n\n")[2].partition("\n\n")[0])
                )
            ),
        )
    return True
