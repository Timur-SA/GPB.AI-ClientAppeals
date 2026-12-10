from typing import cast

from pipeline.DataModels import AgentState
from pipeline.orchestrator.tools import ClassifyResult, ToolBox


class ClassificationNode:
    name = "classification"
    requires = frozenset({"text_model"})
    writes = frozenset({"classification"})
    allowed_tools = frozenset({"classify_request"})

    def __init__(self, tools: ToolBox) -> None:
        self.tools = tools

    def __call__(self, state: AgentState) -> AgentState:
        result = cast(
            ClassifyResult,
            self.tools.invoke(
                "classify_request",
                {"text": state.text_model, "context": state.crm_context},
            ),
        )
        return state.model_copy(update={"classification": result.classification})
