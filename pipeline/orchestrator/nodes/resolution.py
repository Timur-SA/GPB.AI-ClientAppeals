from typing import cast
from uuid import UUID

from pipeline.agent_intake.tickets import CreateTicketResult, TicketRecord
from pipeline.DataModels import AgentState, EscalationReason, Priority, ResolutionType
from pipeline.l2.briefing import L2Briefing, build_l2_briefing
from pipeline.orchestrator.finalize import finalize
from pipeline.orchestrator.policy import escalation_cause, escalation_rule
from pipeline.orchestrator.tools import ToolBox
from pydantic import JsonValue

CATEGORY_PRODUCTS = {
    "credits": "loans",
    "account_info": "accounts",
    "payments_transfers": "payments",
}


def _ticket_product(state: AgentState, briefing: L2Briefing | None = None) -> str:
    if briefing and briefing.reference:
        category = briefing.reference.product
    else:
        category = state.classification.category if state.classification else "other"
    return CATEGORY_PRODUCTS.get(category, category)


def _escalation_reason(state: AgentState) -> str:
    cause = escalation_cause(state) or EscalationReason.SYSTEM_FALLBACK
    return cause.value


def _ticket_summary(state: AgentState) -> str:
    classification = state.classification
    if classification is None:
        return "Обращение передано специалисту"
    subcategory = classification.subcategory or "general"
    return f"{classification.category}/{subcategory} ({classification.complexity.value})"


class _TicketNode:
    allowed_tools: frozenset[str]
    writes: frozenset[str]
    is_stub = True

    def __init__(self, tools: ToolBox) -> None:
        self.tools = tools

    def _create_ticket(
        self, state: AgentState, briefing: L2Briefing | None = None
    ) -> CreateTicketResult:
        classification = state.classification
        return cast(
            CreateTicketResult,
            self.tools.invoke(
                "create_ticket",
                {
                    "request_id": UUID(state.request_id),
                    "client_id": state.client_id,
                    "product": _ticket_product(state, briefing),
                    "priority": classification.priority if classification else Priority.HIGH,
                    "entities": briefing.entities.model_dump(mode="json") if briefing else {},
                    "summary": briefing.summary if briefing else _ticket_summary(state),
                    "draft": briefing.draft if briefing else "",
                },
            ),
        )

    def describe(self, state: AgentState) -> dict[str, JsonValue]:
        return {
            "ticket_id": str(state.ticket_id) if state.ticket_id else None,
            "queue": state.ticket_queue,
            "reply_generated": False,
        }


class AutoNode(_TicketNode):
    name = "auto"
    requires = frozenset({"request_id", "client_id", "classification"})
    writes = frozenset({"decision", "reasons", "ticket_id", "ticket_queue"})
    allowed_tools = frozenset({"create_ticket"})

    def __call__(self, state: AgentState) -> AgentState:
        ticket = self._create_ticket(state)
        return finalize(
            state.model_copy(
                update={
                    "decision": ResolutionType.AUTO.value,
                    "ticket_id": ticket.ticket_id,
                    "ticket_queue": ticket.queue,
                }
            )
        )


class L2Node(_TicketNode):
    name = "l2"
    requires = frozenset({"request_id", "client_id", "classification"})
    writes = frozenset({"decision", "reasons", "ticket_id", "ticket_queue"})
    allowed_tools = frozenset({"create_ticket", "route_ticket"})
    is_stub = False

    def __call__(self, state: AgentState) -> AgentState:
        briefing = build_l2_briefing(
            state.text_raw,
            state.mask_map,
            (hit.chunk for hit in state.retrieved_chunks),
            text_l2=state.text_l2,
        )
        ticket = self._create_ticket(state, briefing)
        routed = cast(
            TicketRecord,
            self.tools.invoke(
                "route_ticket",
                {
                    "request_id": UUID(state.request_id),
                    "product": _ticket_product(state, briefing),
                },
            ),
        )
        return finalize(
            state.model_copy(
                update={
                    "decision": ResolutionType.L2.value,
                    "ticket_id": ticket.ticket_id,
                    "ticket_queue": routed.queue,
                }
            )
        )


class ClarifyNode:
    name = "clarify"
    requires = frozenset({"request_id", "clarification"})
    writes = frozenset({"decision", "reasons"})
    allowed_tools = frozenset()
    is_stub = False

    def __call__(self, state: AgentState) -> AgentState:
        return finalize(state.model_copy(update={"decision": ResolutionType.CLARIFY.value}))


class EscalatedNode(_TicketNode):
    name = "escalated"
    requires = frozenset({"request_id", "client_id"})
    writes = frozenset({"decision", "reasons", "ticket_id", "ticket_queue"})
    allowed_tools = frozenset({"create_ticket", "escalate_to_human"})

    def __call__(self, state: AgentState) -> AgentState:
        briefing = build_l2_briefing(
            "",
            state.mask_map,
            (hit.chunk for hit in state.retrieved_chunks),
            text_l2=state.text_l2 or "",
            manual_review=True,
        )
        ticket = self._create_ticket(state)
        escalated = cast(
            TicketRecord,
            self.tools.invoke(
                "escalate_to_human",
                {
                    "request_id": UUID(state.request_id),
                    "reason": _escalation_reason(state),
                    "priority": (
                        state.classification.priority if state.classification else Priority.HIGH
                    ),
                    "entities": {
                        **briefing.entities.model_dump(mode="json"),
                        "channel": state.channel.value,
                        "category": state.classification.category if state.classification else None,
                        "subcategory": state.classification.subcategory
                        if state.classification
                        else None,
                    },
                    "summary": briefing.summary,
                    "draft": briefing.draft,
                },
            ),
        )
        return finalize(
            state.model_copy(
                update={
                    "decision": ResolutionType.ESCALATED.value,
                    "ticket_id": ticket.ticket_id,
                    "ticket_queue": escalated.queue,
                }
            )
        )

    def describe(self, state: AgentState) -> dict[str, JsonValue]:
        details = super().describe(state)
        details["escalation_reason"] = state.reasons[0] if state.reasons else None
        details["routing_rule"] = escalation_rule(state)
        return details
