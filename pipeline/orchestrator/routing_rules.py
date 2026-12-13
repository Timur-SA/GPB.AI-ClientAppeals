"""Deterministic routing rules shared by classifier backends and policy."""

FINANCIAL_MARKERS = ("верните", "возврат", "спишите", "разблокир", "изменение лимит")


def requires_financial_review(text: str) -> bool:
    folded = text.casefold()
    return any(marker in folded for marker in FINANCIAL_MARKERS)
