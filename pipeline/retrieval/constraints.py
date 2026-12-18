"""Conservative vetoes for explicit quantitative requirements in a question."""

import re

from .chunks import Chunk

_TIME_UNITS = (
    r"секунд\w*",
    r"минут\w*",
    r"час(?:а|ов|ы|у|е)?",
    r"(?:сут(?:ки|ок|ках|ками)|суточ\w*|день|дня|дней|дни|дневн\w*)",
    r"недел\w*",
    r"(?:месяц\w*|месяч\w*)",
    r"(?:год\w*|лет|годов\w*)",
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
    rf"\b(?:числ[оауе]|количеств\w*)\s+{_COUNT_NOUN}\b|\bсколько\s+{_COUNT_NOUN}\b"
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


def covers_quantitative_constraints(question: str, chunk: Chunk) -> bool:
    """Reject missing count, duration or explicit period; never establish support alone."""
    question = question.casefold().replace("ё", "е")
    evidence = chunk.text.casefold().replace("ё", "е")
    # A repeated FAQ question is not evidence that the bank publishes the value.
    if chunk.chunk_id.startswith("faq-"):
        parts = evidence.split("\n\n", 2)
        if len(parts) == 3:
            evidence = parts[2]
    asks_count = _COUNT_QUESTION.search(question) is not None
    if asks_count and not _COUNT_VALUE.search(evidence):
        return False
    if _DURATION_QUESTION.search(question) and not _DURATION_VALUE.search(evidence):
        return False
    if _LIMIT_QUESTION.search(question) and not (
        _LIMIT_VALUE.search(evidence) or _COUNT_VALUE.search(evidence)
    ):
        return False
    if asks_count or re.search(r"\bлимит\w*\b", question):
        for unit in _TIME_UNITS:
            if re.search(
                rf"\b(?:за|в|на) (?:\d+ |один |одну |одни )?{unit}\b", question
            ) and not re.search(rf"\b{unit}\b", evidence):
                return False
    return True
