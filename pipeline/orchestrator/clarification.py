"""Resolve short answers to the card-limit clarification in the same thread."""

import re

from pipeline.DataModels import AgentState

CARD_LIMIT_QUESTION = re.compile(
    r"(?:какой|где посмотреть|как узнать) (?:установлен )?лимит(?: по карте)?[?.!]*"
)

_LIMIT_OPERATIONS = {
    "снятие наличных": r"(?:на )?снятие (?:наличных|налички)",
    "покупки": r"(?:на )?(?:покупки|оплату покупок)",
    "переводы": r"(?:на )?переводы?",
}


def is_card_limit_question(text: str) -> bool:
    return CARD_LIMIT_QUESTION.fullmatch(" ".join(text.casefold().split())) is not None


def resolved_card_limit_question(state: AgentState) -> str | None:
    if not state.history or state.attachments_meta:
        return None
    previous = state.history[-1]
    if not previous.awaiting_clarification or not is_card_limit_question(previous.text_model):
        return None
    reply = " ".join(state.text_model.casefold().split()).rstrip("?.! ")
    for operation, pattern in _LIMIT_OPERATIONS.items():
        if re.fullmatch(pattern, reply):
            return f"Какой лимит по карте на {operation}?"
    return None
