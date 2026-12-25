from typing import cast

from pipeline.DataModels import AgentState, ClientSegment
from pipeline.orchestrator.tools import EnrichClientResult, ToolBox
from pydantic import JsonValue


class CrmNode:
    name = "crm"
    is_stub = False
    requires = frozenset({"client_id"})
    writes = frozenset({"crm_context", "crm_degraded", "reasons"})
    allowed_tools = frozenset({"enrich_client_context"})

    def __init__(self, tools: ToolBox) -> None:
        self.tools = tools

    def __call__(self, state: AgentState) -> AgentState:
        if state.batch_profile is not None:
            return state.model_copy(
                update={
                    "crm_context": state.batch_profile,
                    "crm_degraded": state.batch_profile.client_segment is ClientSegment.UNKNOWN,
                }
            )
        result = cast(
            EnrichClientResult,
            self.tools.invoke("enrich_client_context", {"client_id": state.client_id}),
        )
        reasons = list(state.reasons)
        degraded = result.degraded or result.context.client_segment is ClientSegment.UNKNOWN
        if degraded and "crm_degraded" not in reasons:
            reasons.append("crm_degraded")

        return state.model_copy(
            update={
                "crm_context": result.context,
                "crm_degraded": degraded,
                "reasons": reasons,
            }
        )

    def describe(self, state: AgentState) -> dict[str, JsonValue]:
        context = state.crm_context
        return {
            "source": "batch_profile" if state.batch_profile is not None else "mock_crm",
            "segment": context.client_segment.value if context else None,
            "products": len(context.active_products) if context else 0,
            "enriched": bool(context and context.is_enriched),
            "degraded": state.crm_degraded,
        }
