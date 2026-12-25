import logging
from sqlite3 import Error as SQLiteError
from typing import TYPE_CHECKING, cast
from uuid import UUID

from pipeline.agent_intake.delivery import SendReplyResult
from pipeline.agent_intake.tickets import CreateTicketResult, TicketRecord
from pipeline.answers import check_verified_answer
from pipeline.DataModels import (
    AgentState,
    EscalationReason,
    IntentResult,
    Priority,
    ResolutionType,
)
from pipeline.l2.briefing import (
    DraftContext,
    DraftGenerator,
    L2Briefing,
    build_handoff_draft,
    build_l2_briefing,
)
from pipeline.l2.entities import redact_residual_numbers
from pipeline.orchestrator.finalize import finalize
from pipeline.orchestrator.policy import auto_answer_ready, escalation_cause, escalation_rule
from pipeline.orchestrator.tools import ToolBox
from pydantic import JsonValue

if TYPE_CHECKING:
    from pipeline.llm_queue.store import JobStore

logger = logging.getLogger(__name__)

CATEGORY_PRODUCTS = {
    "credits": "loans",
    "account_info": "accounts",
    "payments_transfers": "payments",
}
_PRIORITY_RANK = {
    Priority.LOW: 0,
    Priority.NORMAL: 1,
    Priority.HIGH: 2,
    Priority.CRITICAL: 3,
}


def _intent_excerpt(intent: IntentResult, limit: int = 240) -> str:
    compact = " ".join(intent.text_l2.split())
    if len(compact) <= limit:
        return compact
    return compact[: limit - 1].rstrip() + "…"


def _intent_status(intent: IntentResult) -> str:
    if intent.decision == ResolutionType.AUTO.value:
        return "автоответ отправлен"
    if intent.decision == ResolutionType.L2.value:
        return "передан специалисту L2"
    if intent.decision == ResolutionType.ESCALATED.value:
        reason = intent.reasons[0] if intent.reasons else "ручная проверка"
        return f"эскалация специалисту ({reason})"
    return "нужно уточнение"


def _intent_lines(state: AgentState) -> list[str]:
    return [
        f"{index}. [{_intent_status(intent)}] «{_intent_excerpt(intent)}»."
        for index, intent in enumerate(state.intents, start=1)
    ]


def _intent_draft_lines(state: AgentState) -> list[str]:
    lines = []
    for index, intent in enumerate(state.intents, start=1):
        excerpt = _intent_excerpt(intent)
        if intent.decision == ResolutionType.AUTO.value:
            lines.append(f"{index}. «{excerpt}» — клиенту отправлен проверенный FAQ-ответ.")
        elif intent.decision == ResolutionType.ESCALATED.value:
            reason = intent.reasons[0] if intent.reasons else "ручная проверка"
            lines.append(f"{index}. «{excerpt}» — передано специалисту: {reason}.")
        elif intent.decision == ResolutionType.L2.value:
            category = (
                f"{intent.classification.category}/{intent.classification.subcategory or 'general'}"
                if intent.classification
                else "general"
            )
            lines.append(f"{index}. «{excerpt}» — требует обработки L2 ({category}).")
        else:
            lines.append(
                f"{index}. «{excerpt}» — требуется уточнение: "
                f"{intent.clarification or 'уточните детали'}."
            )
    return lines


def _multi_intent_briefing(
    state: AgentState, draft_generator: DraftGenerator | None = None
) -> L2Briefing:
    briefing = build_l2_briefing(
        state.text_raw,
        state.mask_map,
        (hit.chunk for hit in state.retrieved_chunks),
        text_l2=state.text_l2,
        draft_generator=draft_generator,
        previous_attempts=tuple(message.text_model for message in state.history),
        questions=tuple(
            (intent.text_l2, intent.classification.category if intent.classification else None)
            for intent in state.intents
        ),
    )
    lines = _intent_lines(state)
    if not lines:
        return briefing
    breakdown = "\n\nРазбор по вопросам:\n" + "\n".join(lines)
    draft_breakdown = "\n\nРазбор по вопросам:\n" + "\n".join(_intent_draft_lines(state))
    return briefing.model_copy(
        update={
            "summary": f"{briefing.summary}{breakdown}",
            "draft": f"{briefing.draft}{draft_breakdown}",
        }
    )


def _primary_intent(state: AgentState, decisions: frozenset[str]) -> IntentResult | None:
    for intent in state.intents:
        if intent.decision in decisions:
            return intent
    return state.intents[0] if state.intents else None


def _ticket_product(
    state: AgentState,
    briefing: L2Briefing | None = None,
    *,
    decisions: frozenset[str] = frozenset(
        {ResolutionType.L2.value, ResolutionType.ESCALATED.value}
    ),
) -> str:
    if state.intents:
        primary = _primary_intent(state, decisions)
        if primary is not None and primary.classification is not None:
            category = primary.classification.category
            return CATEGORY_PRODUCTS.get(category, category)
    if briefing and briefing.reference:
        category = briefing.reference.product
    else:
        category = state.classification.category if state.classification else "other"
    return CATEGORY_PRODUCTS.get(category, category)


def _ticket_priority(state: AgentState) -> Priority:
    classifications = [
        intent.classification for intent in state.intents if intent.classification is not None
    ]
    if classifications:
        return max(
            (classification.priority for classification in classifications),
            key=lambda priority: _PRIORITY_RANK[priority],
        )
    return state.classification.priority if state.classification else Priority.HIGH


def _intent_entities(state: AgentState) -> list[dict[str, JsonValue]]:
    return [
        {
            "index": intent.index,
            "decision": intent.decision,
            "reasons": [*intent.reasons],
            "category": intent.classification.category if intent.classification else None,
            "subcategory": intent.classification.subcategory if intent.classification else None,
        }
        for intent in state.intents
    ]


def _escalation_reason(state: AgentState) -> str:
    if state.intents:
        for intent in state.intents:
            if intent.decision == ResolutionType.ESCALATED.value and intent.reasons:
                return intent.reasons[0]
        cause = escalation_cause(state)
        return cause.value if cause is not None else EscalationReason.SYSTEM_FALLBACK.value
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
        entities: dict[str, JsonValue] = (
            briefing.entities.model_dump(mode="json") if briefing else {}
        )
        if state.intents:
            entities["intents"] = cast(JsonValue, _intent_entities(state))
        return cast(
            CreateTicketResult,
            self.tools.invoke(
                "create_ticket",
                {
                    "request_id": UUID(state.request_id),
                    "client_id": state.client_id,
                    "product": _ticket_product(state, briefing),
                    "priority": _ticket_priority(state),
                    "entities": entities,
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
        }


class AutoNode(_TicketNode):
    name = "auto"
    requires = frozenset({"request_id", "client_id", "classification"})
    writes = frozenset(
        {
            "decision",
            "reasons",
            "ticket_id",
            "ticket_queue",
            "ticket_status",
            "reply_sent",
            "reply_verified",
            "answer",
        }
    )
    allowed_tools = frozenset({"create_ticket", "send_reply", "resolve_ticket"})

    def __init__(self, tools: ToolBox, jobs: JobStore | None = None) -> None:
        super().__init__(tools)
        self.jobs = jobs

    def _queue_answer(self, state: AgentState, jobs: JobStore) -> AgentState:
        """Передаёт ответ на генерацию и проверку. Карточка пригодится, если его отклонят."""
        assert state.classification is not None
        chunks = [hit.chunk for hit in state.retrieved_chunks[:3]]
        briefing = build_l2_briefing(state.text_raw, state.mask_map, chunks, text_l2=state.text_l2)
        ticket = self._create_ticket(state, briefing)
        jobs.add_answer(
            UUID(state.request_id),
            redact_residual_numbers(state.resolved_question or state.text_model),
            chunks,
            state.classification,
            tuple(state.mask_map.values()),
        )
        return finalize(
            state.model_copy(
                update={
                    "decision": ResolutionType.AUTO.value,
                    "ticket_id": ticket.ticket_id,
                    "ticket_queue": ticket.queue,
                    "ticket_status": "queued",
                }
            )
        )

    def _send_multi_intent_auto(self, state: AgentState) -> AgentState:
        answers: list[str] = []
        first_chunk_id: str | None = None
        for intent in state.intents:
            if intent.decision != ResolutionType.AUTO.value or intent.answer is None:
                raise RuntimeError("multi-intent auto requires verified answers for every intent")
            if len(intent.retrieved_chunks) != 1:
                raise RuntimeError("multi-intent auto requires exactly one source per intent")
            chunk = intent.retrieved_chunks[0].chunk
            verdict = check_verified_answer(intent.answer, chunk, intent.classification)
            if not verdict.allowed:
                raise RuntimeError(f"output guardrail rejected the reply: {verdict.reason}")
            answers.append(intent.answer.text)
            if first_chunk_id is None:
                first_chunk_id = chunk.chunk_id
        if first_chunk_id is None:
            raise RuntimeError("multi-intent auto has no answers")
        ticket = self._create_ticket(state)
        delivery = cast(
            SendReplyResult,
            self.tools.invoke(
                "send_reply",
                {
                    "request_id": UUID(state.request_id),
                    "client_id": state.client_id,
                    "chunk_id": first_chunk_id,
                    "text": "\n\n".join(answers),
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
                    "reply_verified": True,
                    "answer": state.intents[0].answer,
                }
            )
        )

    def __call__(self, state: AgentState) -> AgentState:
        if state.intents:
            return self._send_multi_intent_auto(state)
        if (
            self.jobs is not None
            and not state.inline
            and state.grounding == "supported"
            and state.retrieved_chunks
        ):
            return self._queue_answer(state, self.jobs)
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


class _Postponed:
    """Запоминает данные для черновика. Пока он в очереди, в тикете текст регламента."""

    context: DraftContext | None = None

    def __call__(self, context: DraftContext) -> str:
        self.context = context
        return ""


class L2Node(_TicketNode):
    name = "l2"
    requires = frozenset({"request_id", "client_id", "classification"})
    writes = frozenset({"decision", "reasons", "ticket_id", "ticket_queue", "ticket_status"})
    allowed_tools = frozenset({"create_ticket", "route_ticket"})

    def __init__(
        self,
        tools: ToolBox,
        draft_generator: DraftGenerator | None = None,
        jobs: JobStore | None = None,
    ) -> None:
        super().__init__(tools)
        self.draft_generator = draft_generator
        self.jobs = jobs

    def __call__(self, state: AgentState) -> AgentState:
        postponed = _Postponed() if self.jobs is not None and not state.inline else None
        generator = None if state.inline else postponed or self.draft_generator
        if state.intents:
            briefing = _multi_intent_briefing(state, generator)
            product = _ticket_product(
                state, briefing, decisions=frozenset({ResolutionType.L2.value})
            )
        else:
            briefing = build_l2_briefing(
                state.text_raw,
                state.mask_map,
                (hit.chunk for hit in state.retrieved_chunks),
                text_l2=state.text_l2,
                draft_generator=generator,
                previous_attempts=tuple(message.text_model for message in state.history),
                product=state.classification.category if state.classification else None,
            )
            product = _ticket_product(state, briefing)
        ticket = self._create_ticket(state, briefing)
        routed = cast(
            TicketRecord,
            self.tools.invoke(
                "route_ticket",
                {
                    "request_id": UUID(state.request_id),
                    "product": product,
                },
            ),
        )
        if self.jobs is not None and postponed is not None and postponed.context is not None:
            try:
                self.jobs.add_draft(UUID(state.request_id), postponed.context)
            except SQLiteError:
                logger.warning("L2 draft could not be queued")
        return finalize(
            state.model_copy(
                update={
                    "decision": ResolutionType.L2.value,
                    "ticket_id": ticket.ticket_id,
                    "ticket_queue": routed.queue,
                    "ticket_status": routed.status,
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
        if state.intents:
            briefing = _multi_intent_briefing(state)
        else:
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
        if state.intents:
            entities["intents"] = cast(JsonValue, _intent_entities(state))
        reason = EscalationReason(_escalation_reason(state))
        draft = build_handoff_draft(reason, briefing.entities)
        if state.intents:
            draft = f"{draft}\n\nРазбор по вопросам:\n" + "\n".join(_intent_draft_lines(state))
        escalated = cast(
            TicketRecord,
            self.tools.invoke(
                "escalate_to_human",
                {
                    "request_id": UUID(state.request_id),
                    "reason": reason.value,
                    "priority": _escalated_priority(state),
                    "entities": entities,
                    "summary": briefing.summary or _ticket_summary(state),
                    "draft": draft,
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
