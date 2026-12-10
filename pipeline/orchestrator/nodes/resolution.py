from typing import cast
from uuid import UUID

from pipeline.agent_intake.tickets import CreateTicketResult
from pipeline.DataModels import AgentState, EscalationReason, Priority, ResolutionType
from pipeline.orchestrator.policy import escalation_cause
from pipeline.orchestrator.tools import ToolBox


def _ticket_summary(state: AgentState) -> str:
    classification = state.classification
    if classification is None:
        return "Обращение передано специалисту"
    subcategory = classification.subcategory or "general"
    return f"{classification.category}/{subcategory} ({classification.complexity.value})"


class _TicketNode:
    allowed_tools: frozenset[str]
    writes: frozenset[str]

    def __init__(self, tools: ToolBox) -> None:
        self.tools = tools

    def _create_ticket(self, state: AgentState) -> UUID:
        classification = state.classification
        result = cast(
            CreateTicketResult,
            self.tools.invoke(
                "create_ticket",
                {
                    "request_id": UUID(state.request_id),
                    "client_id": state.client_id,
                    "product": classification.category if classification else "other",
                    "priority": classification.priority if classification else Priority.HIGH,
                    "entities": {},
                    "summary": _ticket_summary(state),
                    "draft": "",
                },
            ),
        )
        return result.ticket_id


class AutoNode(_TicketNode):
    name = "auto"
    requires = frozenset({"request_id", "client_id", "classification"})
    writes = frozenset({"decision", "ticket_id"})
    allowed_tools = frozenset({"create_ticket"})

    def __call__(self, state: AgentState) -> AgentState:
        ticket_id = self._create_ticket(state)
        return state.model_copy(
            update={"decision": ResolutionType.AUTO.value, "ticket_id": ticket_id}
        )


class L2Node(_TicketNode):
    name = "l2"
    requires = frozenset({"request_id", "client_id", "classification"})
    writes = frozenset({"decision", "ticket_id"})
    allowed_tools = frozenset({"create_ticket", "route_ticket"})

    def __call__(self, state: AgentState) -> AgentState:
        ticket_id = self._create_ticket(state)
        self.tools.invoke(
            "route_ticket",
            {
                "request_id": UUID(state.request_id),
                "product": state.classification.category,
            },
        )
        return state.model_copy(
            update={"decision": ResolutionType.L2.value, "ticket_id": ticket_id}
        )


class EscalatedNode(_TicketNode):
    name = "escalated"
    requires = frozenset({"request_id", "client_id"})
    writes = frozenset({"decision", "reasons", "ticket_id"})
    allowed_tools = frozenset({"create_ticket", "escalate_to_human"})

    def __call__(self, state: AgentState) -> AgentState:
        cause = escalation_cause(state) or EscalationReason.SYSTEM_FALLBACK
        if state.safety is not None and state.safety.reasons:
            reasons = [reason.value for reason in state.safety.reasons]
        else:
            reasons = [cause.value]
        if state.crm_degraded and "crm_degraded" not in reasons:
            reasons.append("crm_degraded")

        ticket_id = self._create_ticket(state)
        self.tools.invoke(
            "escalate_to_human",
            {
                "request_id": UUID(state.request_id),
                "reason": cause.value,
                "priority": (
                    state.classification.priority if state.classification else Priority.HIGH
                ),
                "entities": {},
                "summary": _ticket_summary(state),
                "draft": "",
            },
        )
        return state.model_copy(
            update={
                "decision": ResolutionType.ESCALATED.value,
                "reasons": reasons,
                "ticket_id": ticket_id,
            }
        )
