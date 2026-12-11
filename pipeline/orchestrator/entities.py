import re

AMOUNT_PATTERN = re.compile(
    r"(?<!\d)(?P<amount>\d{1,3}(?:[ \u00a0]\d{3})+|\d+)"
    r"(?:\s*(?P<unit>тыс(?:яч[а-я]*)?|млн|миллион[а-я]*))?"
    r"\s*(?:₽|руб(?:\.|л[а-я]*)?|р\.)",
    re.IGNORECASE,
)

UNIT_MULTIPLIERS = {
    "тыс": 1_000,
    "млн": 1_000_000,
    "миллион": 1_000_000,
}

LARGE_AMOUNT_THRESHOLD = 100_000


def extract_amounts(text: str) -> list[float]:
    amounts: list[float] = []
    for match in AMOUNT_PATTERN.finditer(text):
        value = float(match.group("amount").replace(" ", "").replace("\u00a0", ""))
        unit = (match.group("unit") or "").casefold()
        for prefix, multiplier in UNIT_MULTIPLIERS.items():
            if unit.startswith(prefix):
                value *= multiplier
                break
        amounts.append(value)
    return amounts


def largest_amount(text: str) -> float:
    amounts = extract_amounts(text)
    return max(amounts) if amounts else 0.0


def has_large_amount(text: str) -> bool:
    return largest_amount(text) >= LARGE_AMOUNT_THRESHOLD
