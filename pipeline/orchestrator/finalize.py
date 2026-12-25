from pipeline.agent_intake.history import L2Message
from pipeline.agent_intake.tickets import TicketRecord
from pipeline.DataModels import (
    AgentState,
    Complexity,
    EscalationReason,
    ResolutionType,
    TraceStatus,
)
from pipeline.orchestrator.policy import escalation_cause
from pipeline.retrieval.verified_faq import reviewed_excerpt

FINAL_DECISIONS = frozenset(
    {
        ResolutionType.AUTO.value,
        ResolutionType.L2.value,
        ResolutionType.CLARIFY.value,
        ResolutionType.ESCALATED.value,
    }
)


class InconsistentState(RuntimeError):
    pass


def final_reasons(state: AgentState) -> list[str]:
    if state.decision == ResolutionType.ESCALATED.value:
        cause = escalation_cause(state)
        reasons: list[str] = [cause.value] if cause is not None else []
        if state.intents:
            for intent in state.intents:
                if (
                    intent.decision == ResolutionType.ESCALATED.value
                    and intent.reasons
                    and intent.reasons[0] not in reasons
                ):
                    reasons.append(intent.reasons[0])
        if not reasons:
            reasons = [EscalationReason.SYSTEM_FALLBACK.value]
        if state.safety is not None:
            reasons.extend(
                reason.value for reason in state.safety.reasons if reason.value not in reasons
            )
    elif state.decision == ResolutionType.CLARIFY.value:
        reasons = ["clarification_required"]
    else:
        reasons = ["request_validated"]

    if state.crm_degraded and "crm_degraded" not in reasons:
        reasons.append("crm_degraded")
    return reasons


def finalize(state: AgentState) -> AgentState:
    if state.decision not in FINAL_DECISIONS:
        raise InconsistentState(f"state has no final decision: {state.decision!r}")
    return state.model_copy(update={"reasons": final_reasons(state)})


def assert_consistent(
    state: AgentState,
    *,
    stored: L2Message | None = None,
    ticket: TicketRecord | None = None,
) -> None:
    problems: list[str] = []

    if state.decision not in FINAL_DECISIONS:
        problems.append(f"decision {state.decision!r} is not final")
    if state.thread_id is None:
        problems.append("thread_id is not resolved")
    if not state.trace:
        problems.append("trace is empty")
    else:
        last = state.trace[-1]
        if last.node.value != state.decision:
            problems.append(f"last node {last.node.value} != decision {state.decision}")
        if last.status is not TraceStatus.OK:
            problems.append(f"last node finished with status {last.status.value}")

    if state.reasons != final_reasons(state):
        problems.append(f"reasons {state.reasons} are not derived from state")
    if state.crm_degraded != ("crm_degraded" in state.reasons):
        problems.append("crm_degraded flag and reasons disagree")
    if state.grounding == "supported" and (
        not state.evidence_excerpt
        or not state.retrieved_chunks
        or state.evidence_excerpt not in state.retrieved_chunks[0].chunk.text
    ):
        problems.append("grounding must contain a source and an exact excerpt")
    if state.decision == ResolutionType.CLARIFY.value:
        if not state.clarification or state.grounding != "clarify":
            problems.append("missing clarification")
        if state.ticket_id is not None or state.ticket_queue is not None or ticket is not None:
            problems.append("clarification must not create a ticket")
    else:
        if state.ticket_id is None:
            problems.append("ticket_id is missing")
        if state.ticket_queue is None:
            problems.append("ticket_queue is missing")

    if state.decision in {ResolutionType.AUTO.value, ResolutionType.L2.value}:
        classification = state.classification
        if classification is None:
            problems.append("accepted state has no classification")
        cause = escalation_cause(state)
        if cause is not None:
            problems.append(f"accepted state has escalation cause {cause.value}")
        if classification is not None and state.decision == ResolutionType.AUTO.value:
            if state.intents:
                for intent in state.intents:
                    if intent.decision != ResolutionType.AUTO.value:
                        problems.append("multi-intent auto contains a non-auto intent")
                    if intent.answer is None or intent.grounding != "supported":
                        problems.append("multi-intent auto has no verified answer")
                    if intent.classification is None:
                        problems.append("multi-intent auto intent has no classification")
                if any(
                    len(intent.retrieved_chunks) != 1
                    or not reviewed_excerpt(intent.retrieved_chunks[0].chunk)
                    for intent in state.intents
                ):
                    problems.append("multi-intent auto requires allowed FAQ sources")
                if not state.reply_verified:
                    problems.append("auto decision reply is not verified")
                if not state.reply_sent:
                    problems.append("auto decision reply was not sent")
                if not state.retrieved_chunks or any(
                    not reviewed_excerpt(hit.chunk) for hit in state.retrieved_chunks
                ):
                    problems.append("multi-intent auto requires allowed FAQ sources")
                if state.ticket_status != "auto-resolved":
                    problems.append("auto decision ticket is not auto-resolved")
            else:
                if classification.complexity is not Complexity.SIMPLE:
                    problems.append("auto decision is not simple")
                queued = state.ticket_status == "queued"
                if state.grounding != "supported" or not state.retrieved_chunks:
                    problems.append("auto decision has no admitted source")
                if not queued:
                    if state.answer is None:
                        problems.append("auto decision has no verified answer")
                    if not state.reply_verified:
                        problems.append("auto decision reply is not verified")
                    if len(state.retrieved_chunks) != 1 or not (
                        reviewed_excerpt(state.retrieved_chunks[0].chunk)
                    ):
                        problems.append("auto decision requires exactly one allowed FAQ source")
                if state.reply_sent == queued:
                    problems.append(
                        "queued reply is marked as sent"
                        if queued
                        else "auto decision reply was not sent"
                    )
                if state.ticket_status not in {"auto-resolved", "queued"}:
                    problems.append("auto decision ticket is not auto-resolved")
    elif state.decision == ResolutionType.ESCALATED.value:
        cause = escalation_cause(state)
        recovered = EscalationReason.SYSTEM_FALLBACK.value in state.reasons and any(
            event.status is TraceStatus.ERROR for event in state.trace
        )
        escalated_intent = any(
            intent.decision == ResolutionType.ESCALATED.value for intent in state.intents
        )
        if cause is None:
            if not recovered and not escalated_intent:
                problems.append("escalated state has no escalation cause")
        elif not recovered and cause.value not in state.reasons:
            problems.append(f"escalation cause {cause.value} is missing in reasons")
        if state.safety is not None:
            detector_reasons = {reason.value for reason in state.safety.reasons}
            missing = detector_reasons - set(state.reasons)
            if missing:
                problems.append(f"safety reasons are missing in reasons: {sorted(missing)}")

    if stored is not None:
        if stored.decision != state.decision:
            problems.append(f"stored decision {stored.decision} != {state.decision}")
        if stored.reasons != state.reasons:
            problems.append(f"stored reasons {stored.reasons} != {state.reasons}")
        if stored.text_l2 != (state.text_l2 or ""):
            problems.append("stored text_l2 differs from state")
    if ticket is not None:
        if str(ticket.request_id) != state.request_id:
            problems.append("ticket belongs to another request")
        if ticket.queue != state.ticket_queue:
            problems.append(f"ticket queue {ticket.queue} != {state.ticket_queue}")
        if state.ticket_status is not None and ticket.status != state.ticket_status:
            problems.append(f"ticket status {ticket.status} != {state.ticket_status}")

    if problems:
        raise InconsistentState("; ".join(problems))
