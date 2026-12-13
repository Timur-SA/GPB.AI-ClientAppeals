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

FINAL_DECISIONS = frozenset(
    {
        ResolutionType.AUTO.value,
        ResolutionType.L2.value,
        ResolutionType.ESCALATED.value,
    }
)


class InconsistentState(RuntimeError):
    pass


def final_reasons(state: AgentState) -> list[str]:
    if state.decision == ResolutionType.ESCALATED.value:
        if state.safety is not None and state.safety.reasons:
            reasons = [reason.value for reason in state.safety.reasons]
        else:
            cause = escalation_cause(state) or EscalationReason.SYSTEM_FALLBACK
            reasons = [cause.value]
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
        if classification is not None:
            if (
                state.decision == ResolutionType.AUTO.value
                and classification.complexity is not Complexity.SIMPLE
            ):
                problems.append("auto decision is not simple")
            if (
                state.decision == ResolutionType.L2.value
                and classification.complexity is Complexity.SIMPLE
            ):
                problems.append("l2 decision is simple")
    else:
        cause = escalation_cause(state)
        recovered = (
            EscalationReason.SYSTEM_FALLBACK.value in state.reasons
            and any(event.status is TraceStatus.ERROR for event in state.trace)
        )
        if cause is None:
            if not recovered:
                problems.append("escalated state has no escalation cause")
        elif cause.value not in state.reasons:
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

    if problems:
        raise InconsistentState("; ".join(problems))
