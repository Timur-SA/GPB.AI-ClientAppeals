import re
from typing import cast

from pipeline.DataModels import AgentState
from pipeline.orchestrator.clarification import resolved_card_limit_question
from pipeline.orchestrator.tools import ClassifyResult, ToolBox
from pydantic import JsonValue


def faq_scenario(text: str) -> str | None:
    """Track knowledge gaps independently of the trained label and confidence."""
    folded = text.casefold().replace("ё", "е")
    if re.search(r"\b(?:вход\w*|войти|авторизац\w*)\b", folded) and re.search(
        r"\b(?:ошибк\w*|сбо[йяи]|техническ\w*)\b", folded
    ):
        return "login_incident"
    reissue = re.search(r"\bперевыпу(?:ск|ст|щ)\w*\b", folded)
    replacement = re.search(r"\b(?:замен\w*|меняю|поменял[аи]?)\b", folded) and re.search(
        r"\b(?:карт\w*|кредитк\w*)\b", folded
    )
    if reissue or replacement:
        # A submitted order or personal delivery question takes precedence
        # over a generic request for a published duration.
        if re.search(
            r"\b(?:мо(?:й|я|е|и|ю|его|ему|ей|им|их)|мне|у меня|нам|жду|ждем|"
            r"заказ(?:ал[аи]?|ан\w*|а|у)?|подал[аи]?|оформил[аи]?|отправил[аи]?|"
            r"заяв(?:к\w*|лени\w*)|статус\w*|готов\w*|забрать|достав\w*|когда)\b",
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
