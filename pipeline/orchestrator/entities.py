"""Monetary routing uses the same Decimal parser as L2."""

from decimal import Decimal

from pipeline.l2.entities import extract_entities

LARGE_AMOUNT_THRESHOLD = Decimal("100000")


def extract_amounts(text: str) -> list[Decimal]:
    entities = extract_entities(text, {})
    # The routing threshold is denominated in RUB. For a range, its upper
    # bound determines whether the request can involve a large amount.
    return [money.amount for money in entities.amounts if money.currency == "RUB"] + [
        money.high for money in entities.amount_ranges if money.currency == "RUB"
    ]


def largest_amount(text: str) -> Decimal:
    return max(extract_amounts(text), default=Decimal(0))


def has_large_amount(text: str) -> bool:
    return largest_amount(text) >= LARGE_AMOUNT_THRESHOLD
