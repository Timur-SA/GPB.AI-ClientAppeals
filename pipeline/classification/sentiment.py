from pipeline.DataModels import Sentiment

NEGATIVE_MARKERS: tuple[str, ...] = (
    "не работает",
    "не приш",
    "не могу",
    "ошибк",
    "проблем",
    "жалоб",
    "претензи",
    "верните",
    "списал",
    "заблокир",
    "мошен",
    "украл",
    "срочно",
    "плохо",
    "ужас",
    "недовол",
    "разочаров",
)

POSITIVE_MARKERS: tuple[str, ...] = (
    "спасибо",
    "благодар",
    "отлично",
    "хорошо",
    "доволен",
    "удобно",
    "супер",
)


def detect_sentiment(text: str) -> Sentiment:
    folded = text.casefold()
    if not folded.strip():
        return Sentiment.UNKNOWN

    negative = sum(marker in folded for marker in NEGATIVE_MARKERS)
    positive = sum(marker in folded for marker in POSITIVE_MARKERS)
    if negative > positive:
        return Sentiment.NEGATIVE
    if positive > negative:
        return Sentiment.POSITIVE
    return Sentiment.NEUTRAL
