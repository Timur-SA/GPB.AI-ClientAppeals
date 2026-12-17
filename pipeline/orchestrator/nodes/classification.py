from typing import cast

from pipeline.DataModels import AgentState
from pipeline.orchestrator.clarification import resolved_card_limit_question
from pipeline.orchestrator.tools import ClassifyResult, ToolBox
from pydantic import JsonValue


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
        }
