from typing import cast

from pipeline.agent_intake.safety import attachment_texts_for
from pipeline.DataModels import AgentState, EscalationReason, SafetyVerdict
from pipeline.orchestrator.tools import DetectSafetyResult, ToolBox
from pydantic import JsonValue


class SafetyNode:
    name = "safety"
    is_stub = False
    requires = frozenset({"text_raw", "attachments_meta", "has_sensitive_data"})
    writes = frozenset({"safety"})
    allowed_tools = frozenset({"detect_safety_issues"})

    def __init__(self, tools: ToolBox) -> None:
        self.tools = tools

    def __call__(self, state: AgentState) -> AgentState:
        result = cast(
            DetectSafetyResult,
            self.tools.invoke(
                "detect_safety_issues",
                {
                    "text": state.text_raw,
                    "attachments_meta": state.attachments_meta,
                    "attachment_texts": attachment_texts_for(state.attachments_meta),
                    "has_sensitive_data": state.has_sensitive_data,
                },
            ),
        )
        reasons = list(result.reasons)
        if state.intake_degraded and EscalationReason.SYSTEM_FALLBACK not in reasons:
            reasons.append(EscalationReason.SYSTEM_FALLBACK)

        return state.model_copy(update={"safety": SafetyVerdict(reasons=reasons)})

    def describe(self, state: AgentState) -> dict[str, JsonValue]:
        reasons = [reason.value for reason in state.safety.reasons] if state.safety else []
        return cast(
            dict[str, JsonValue],
            {"detector_reasons": reasons, "blocks": bool(state.safety and state.safety.blocks)},
        )
