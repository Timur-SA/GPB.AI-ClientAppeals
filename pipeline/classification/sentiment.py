import re

from pipeline.DataModels import Sentiment

NEGATIVE_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(pattern)
    for pattern in (
        r"\bнедовол\w*",
        r"\bнеудоб\w*",
        r"\bнеприятн\w*",
        r"\bнеинтерес\w*",
        r"\bнехорошо\b",
        r"\bне\s+(?:очень\s+)?(?:довол\w*|удобн\w*|нрав\w*|устраива\w*|хорош\w*)",
        r"\bне\s+сам\w*\s+лучш\w*",
        r"\bне\s+работает\b",
        r"\bне\s+приш\w*",
        r"\bне\s+могу\b",
        r"\bошибк\w*",
        r"\bпроблем\w*",
        r"\bжалоб\w*",
        r"\bпретензи\w*",
        r"\bверните\b",
        r"\bсписал\w*",
        r"\bзаблокир\w*",
        r"\bмошен\w*",
        r"\bукрал\w*",
        r"\bсрочно\b",
        r"\bплохо\b",
        r"\bужас\w*",
        r"\bразочаров\w*",
    )
)

POSITIVE_EXCEPTIONS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(pattern)
    for pattern in (
        r"\bнеплохо\b",
        r"\bне\s+плохо\b",
    )
)

POSITIVE_PATTERNS: tuple[re.Pattern[str], ...] = tuple(
    re.compile(pattern)
    for pattern in (
        r"\bспасибо\b",
        r"\bблагодар\w*",
        r"\bотлично\b",
        r"\bхорошо\b",
        r"\bдовол\w*",
        r"\bудобн\w*",
        r"\bсупер\b",
    )
)


def _matches(text: str, patterns: tuple[re.Pattern[str], ...]) -> bool:
    return any(pattern.search(text) for pattern in patterns)


def detect_sentiment(text: str) -> Sentiment:
    folded = text.casefold()
    if not folded.strip():
        return Sentiment.UNKNOWN

    if _matches(folded, POSITIVE_EXCEPTIONS):
        return Sentiment.POSITIVE
    if _matches(folded, NEGATIVE_PATTERNS):
        return Sentiment.NEGATIVE
    if _matches(folded, POSITIVE_PATTERNS):
        return Sentiment.POSITIVE
    return Sentiment.NEUTRAL
