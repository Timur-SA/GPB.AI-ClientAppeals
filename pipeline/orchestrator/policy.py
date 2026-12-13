from pipeline.classification.config import CONFIDENCE_THRESHOLD
from pipeline.DataModels import (
    AgentState,
    ClientSegment,
    Complexity,
    EscalationReason,
    Priority,
    Stage,
    TraceStatus,
)
from pipeline.orchestrator.routing_rules import requires_financial_review

HUMAN_SEGMENTS = frozenset({ClientSegment.PREMIUM, ClientSegment.PRIVATE})
CATEGORY_REASONS = {
    "fraud_security": EscalationReason.FRAUD_OR_SECURITY,
    "complaint": EscalationReason.COMPLAINT_OR_LEGAL,
    "cards": EscalationReason.FINANCIAL_ACTION,
    "tariffs_fees": EscalationReason.FINANCIAL_ACTION,
    "credits": EscalationReason.FINANCIAL_ACTION,
    "payments_transfers": EscalationReason.FINANCIAL_ACTION,
}


def escalation_cause(state: AgentState) -> EscalationReason | None:
    if state.safety is not None and state.safety.reasons:
        return state.safety.reasons[0]
    if state.intake_degraded or any(
        event.status is TraceStatus.ERROR and event.edge is Stage.ESCALATED for event in state.trace
    ):
        return EscalationReason.SYSTEM_FALLBACK

    classification = state.classification
    if classification is None:
        return EscalationReason.SYSTEM_FALLBACK
    if not classification.taxonomy_valid:
        return EscalationReason.LOW_CONFIDENCE
    if classification.confidence < CONFIDENCE_THRESHOLD:
        return EscalationReason.LOW_CONFIDENCE
    if classification.category == "other":
        return EscalationReason.OUT_OF_DOMAIN
    if classification.complexity is Complexity.ESCALATION:
        return CATEGORY_REASONS.get(classification.category, EscalationReason.COMPLAINT_OR_LEGAL)
    if requires_financial_review(state.text_model):
        return EscalationReason.FINANCIAL_ACTION
    if state.crm_context is not None and state.crm_context.client_segment in HUMAN_SEGMENTS:
        return EscalationReason.VIP_OR_LARGE_AMOUNT
    if classification.priority is Priority.CRITICAL:
        return EscalationReason.FINANCIAL_ACTION
    return None


def resolve(state: AgentState) -> Stage:
    if state.stage is Stage.INTAKE:
        return Stage.CRM
    if state.stage is Stage.CRM:
        return Stage.SAFETY
    if state.stage is Stage.SAFETY:
        if state.safety is not None and state.safety.blocks:
            return Stage.ESCALATED
        return Stage.CLASSIFICATION

    if escalation_cause(state) is not None:
        return Stage.ESCALATED
    classification = state.classification
    assert classification is not None
    return Stage.AUTO if classification.complexity is Complexity.SIMPLE else Stage.L2
