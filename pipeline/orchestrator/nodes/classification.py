import re
from typing import cast

from pipeline.DataModels import AgentState
from pipeline.orchestrator.clarification import resolved_card_limit_question
from pipeline.orchestrator.tools import ClassifyResult, ToolBox
from pydantic import JsonValue


# Associate replacement with its object, not merely a mention of a card
# somewhere in the message. In the reverse order require a subject or
# direct object, excluding attributes such as a certificate about a card.
_CARD_NOUN = r"(?:карт|карточк|кредитк)"
_CARD_MODIFIER = (
    r"(?:(?:стар|нов|утраченн|утерянн|потерянн|просроченн|испорченн|поврежденн|"
    r"дебетов|кредитн|зарплатн|банковск|пластиков|виртуальн|действующ|заблокированн|мо|сво)"
    r"(?:ой|ей|ую|ю|ая|я|ых|их|ые|ие)\s+){0,3}"
)
_CARD_REPLACEMENT = re.compile(
    rf"\b(?:взамен|вместо|замен\w*|меняю|поменял[аи]?|поменять)\s+"
    rf"{_CARD_MODIFIER}{_CARD_NOUN}(?:а|у|и|ы|е|ой|ами|ах)?\b"
    rf"|\b{_CARD_NOUN}(?:а|у)\s+(?:взамен|вместо|на замену)\b"
)


def faq_scenario(text: str) -> str | None:
    """Track knowledge gaps independently of the trained label and confidence."""
    folded = text.casefold().replace("ё", "е")
    if re.search(r"\b(?:вход\w*|войти|авторизац\w*)\b", folded) and re.search(
        r"\b(?:ошибк\w*|сбо[йяи]|техническ\w*)\b", folded
    ):
        return "login_incident"
    reissue = re.search(r"\bперевыпу(?:ск|ст|щ)\w*\b", folded)
    replacement = _CARD_REPLACEMENT.search(folded)
    if reissue or replacement:
        # A submitted order or personal delivery question takes precedence
        # over a generic request for a published duration.
        if re.search(
            r"\b(?:мо(?:й|я|е|и|ю|его|ему|ей|им|их)|мне|у меня|нам|жду|ждем|"
            r"заказ(?:ал[аи]?|ан\w*|а|у)?|подал[аи]?|оформил[аи]?|отправил[аи]?|"
            r"заяв(?:к\w*|лени\w*)|статус\w*|готов\w*|забрать|выдан\w*|достав\w*|когда)\b",
            folded,
        ):
            return "reissue_status"
        if re.search(r"\b(?:сколько|долго|срок\w*)\b", folded):
            return "reissue_term"
    return None


class ClassificationNode:
    name = "classification"
    requires = frozenset({"text_model"})
    writes = frozenset({"classification", "resolved_question"})
    allowed_tools = frozenset({"classify_request"})

    def __init__(self, tools: ToolBox, *, resolve_clarification: bool = False) -> None:
        self.tools = tools
        self.resolve_clarification = resolve_clarification

    def is_stub(self, state: AgentState) -> bool:
        return state.classification is None or state.classification.source == "keyword_stub"

    def __call__(self, state: AgentState) -> AgentState:
        resolved = resolved_card_limit_question(state) if self.resolve_clarification else None
        result = cast(
            ClassifyResult,
            self.tools.invoke(
                "classify_request",
                {"text": resolved or state.text_model, "context": state.crm_context},
            ),
        )
        return state.model_copy(
            update={"classification": result.classification, "resolved_question": resolved}
        )

    def describe(self, state: AgentState) -> dict[str, JsonValue]:
        classification = state.classification
        if classification is None:
            return {"source": "unknown"}
        return {
            "source": classification.source,
            "category": classification.category,
            "subcategory": classification.subcategory,
            "complexity": classification.complexity.value,
            "priority": classification.priority.value,
            "sentiment": classification.sentiment.value,
            "confidence": classification.confidence,
            "taxonomy_valid": classification.taxonomy_valid,
            "faq_scenario": faq_scenario(state.text_raw),
        }
