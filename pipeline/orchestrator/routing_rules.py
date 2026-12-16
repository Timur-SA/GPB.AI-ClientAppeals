"""Deterministic routing rules shared by classifier backends and policy."""

FINANCIAL_MARKERS = (
    "верните",
    "возврат",
    "спишите",
    "разблокир",
    "изменение лимит",
    "перенесите дату",
    "перенести дату",
    "перенести платеж",
    "перенести платёж",
    "измените условия",
    "изменить условия",
    "реструктуризац",
)


def requires_financial_review(text: str) -> bool:
    folded = text.casefold()
    return any(marker in folded for marker in FINANCIAL_MARKERS)
