from typing import cast
from uuid import UUID

from pipeline.agent_intake.delivery import SendReplyResult
from pipeline.agent_intake.replies import client_reply
from pipeline.agent_intake.tickets import CreateTicketResult, TicketRecord
from pipeline.answers import check_verified_answer
from pipeline.DataModels import AgentState, EscalationReason, Priority, ResolutionType
from pipeline.l2.briefing import L2Briefing, build_l2_briefing
from pipeline.orchestrator.finalize import finalize
from pipeline.orchestrator.policy import auto_answer_ready, escalation_cause, escalation_rule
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
    is_stub = False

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
        answer = state.answer
        return {
            "ticket_id": str(state.ticket_id) if state.ticket_id else None,
            "queue": state.ticket_queue,
            "ticket_status": state.ticket_status,
            "reply_generated": state.reply_sent and answer is not None,
            "reply_verified": state.reply_verified,
            "reply_sent": state.reply_sent,
            "prompt_tokens": answer.prompt_tokens if answer is not None else 0,
            "completion_tokens": answer.completion_tokens if answer is not None else 0,
            "cost_rub": answer.cost_rub if answer is not None else 0.0,
        }


class AutoNode(_TicketNode):
    name = "auto"
    requires = frozenset({"request_id", "client_id", "classification"})
    writes = frozenset(
        {"decision", "reasons", "ticket_id", "ticket_queue", "ticket_status", "reply_sent"}
    )
    allowed_tools = frozenset({"create_ticket", "send_reply", "resolve_ticket"})

    def __call__(self, state: AgentState) -> AgentState:
        if not auto_answer_ready(state) or state.answer is None:
            raise RuntimeError("auto requires a verified FAQ answer with an admitted source")
        chunk = state.retrieved_chunks[0].chunk
        verdict = check_verified_answer(state.answer, chunk, state.classification)
        if not verdict.allowed:
            raise RuntimeError(f"output guardrail rejected the reply: {verdict.reason}")
        ticket = self._create_ticket(state)
        delivery = cast(
            SendReplyResult,
            self.tools.invoke(
                "send_reply",
                {
                    "request_id": UUID(state.request_id),
                    "client_id": state.client_id,
                    "chunk_id": chunk.chunk_id,
                    "text": state.answer.text,
                },
            ),
        )
        if not delivery.delivered or delivery.status != "sent":
            raise RuntimeError("reply delivery failed")
        resolved = cast(
            TicketRecord,
            self.tools.invoke("resolve_ticket", {"request_id": UUID(state.request_id)}),
        )
        return finalize(
            state.model_copy(
                update={
                    "decision": ResolutionType.AUTO.value,
                    "ticket_id": ticket.ticket_id,
                    "ticket_queue": ticket.queue,
                    "ticket_status": resolved.status,
                    "reply_sent": True,
                }
            )
        )


class L2Node(_TicketNode):
    name = "l2"
    requires = frozenset({"request_id", "client_id", "classification"})
    writes = frozenset({"decision", "reasons", "ticket_id", "ticket_queue", "ticket_status"})
    allowed_tools = frozenset({"create_ticket", "route_ticket"})

    def __call__(self, state: AgentState) -> AgentState:
        briefing = build_l2_briefing(
            state.text_raw,
            state.mask_map,
            (hit.chunk for hit in state.retrieved_chunks),
            text_l2=state.text_l2,
        )
        ticket = self._create_ticket(state, briefing)
        self.tools.invoke(
            "route_ticket",
            {
                "request_id": UUID(state.request_id),
                "product": _ticket_product(state, briefing),
            },
        )
        return finalize(
            state.model_copy(
                update={
                    "decision": ResolutionType.L2.value,
                    "ticket_id": ticket.ticket_id,
                    "ticket_queue": ticket.queue,
                    "ticket_status": ticket.status,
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


def _escalated_priority(state: AgentState) -> Priority:
    priority = state.classification.priority if state.classification else Priority.HIGH
    return Priority.CRITICAL if priority is Priority.CRITICAL else Priority.HIGH


class EscalatedNode(_TicketNode):
    name = "escalated"
    requires = frozenset({"request_id", "client_id"})
    writes = frozenset({"decision", "reasons", "ticket_id", "ticket_queue", "ticket_status"})
    allowed_tools = frozenset({"create_ticket", "escalate_to_human"})

    def __call__(self, state: AgentState) -> AgentState:
        briefing = build_l2_briefing(
            state.text_raw,
            state.mask_map,
            (hit.chunk for hit in state.retrieved_chunks),
            text_l2=state.text_l2,
        )
        ticket = self._create_ticket(state, briefing)
        entities: dict[str, JsonValue] = {
            **briefing.entities.model_dump(mode="json"),
            "crm_degraded": state.crm_degraded,
            "channel": state.channel.value,
            "category": state.classification.category if state.classification else None,
            "subcategory": state.classification.subcategory if state.classification else None,
        }
        escalated = cast(
            TicketRecord,
            self.tools.invoke(
                "escalate_to_human",
                {
                    "request_id": UUID(state.request_id),
                    "reason": _escalation_reason(state),
                    "priority": _escalated_priority(state),
                    "entities": entities,
                    "summary": briefing.summary or _ticket_summary(state),
                    "draft": client_reply(
                        state.model_copy(update={"decision": ResolutionType.ESCALATED.value})
                    ),
                },
            ),
        )
        return finalize(
            state.model_copy(
                update={
                    "decision": ResolutionType.ESCALATED.value,
                    "ticket_id": ticket.ticket_id,
                    "ticket_queue": escalated.queue,
                    "ticket_status": escalated.status,
                }
            )
        )

    def describe(self, state: AgentState) -> dict[str, JsonValue]:
        details = super().describe(state)
        details["escalation_reason"] = state.reasons[0] if state.reasons else None
        details["routing_rule"] = escalation_rule(state)
        return details
