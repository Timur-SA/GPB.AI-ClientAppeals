import re
from collections.abc import Callable
from dataclasses import dataclass

from pipeline.agent_intake.safety import attachment_texts_for
from pipeline.classification.config import CONFIDENCE_THRESHOLD
from pipeline.classification.taxonomy import CATEGORIES
from pipeline.DataModels import (
    AgentState,
    ClientSegment,
    Complexity,
    EscalationReason,
    Priority,
    Stage,
)
from pipeline.l2.briefing import has_reviewed_scenario
from pipeline.orchestrator.entities import has_large_amount
from pipeline.orchestrator.routing_rules import requires_financial_review, requires_security_review

HUMAN_SEGMENTS = frozenset({ClientSegment.PREMIUM, ClientSegment.PRIVATE})
CATEGORY_REASONS = {
    "fraud_security": EscalationReason.FRAUD_OR_SECURITY,
    "complaint": EscalationReason.COMPLAINT_OR_LEGAL,
    "cards": EscalationReason.FINANCIAL_ACTION,
    "tariffs_fees": EscalationReason.FINANCIAL_ACTION,
    "credits": EscalationReason.FINANCIAL_ACTION,
    "payments_transfers": EscalationReason.FINANCIAL_ACTION,
}
LEGAL_PATTERN = re.compile(
    r"\b(?:жалоб\w*|претензи\w*|суд(?:а|у|ом|е|ы|ов|ам|ами|ах)?|"
    r"иск(?:а|у|ом|е|и|ов|ам|ами|ах)?|юрист\w*|угроз\w*|угрож\w*|"
    r"роспотреб\w*|прокуратур\w*|законодательств\w*)\b|по закону",
    re.IGNORECASE,
)
ADVICE_PATTERN = re.compile(
    r"\b(?:посоветуйте|стоит ли|что выгоднее|какой вклад выгодн\w*|"
    r"налогов\w* консультац\w*|юридическ\w* консультац\w*|"
    r"финансов\w* консультац\w*)",
    re.IGNORECASE,
)
INTENT_GROUPS: dict[str, tuple[str, ...]] = {
    "cards": ("карт",),
    "payments": ("сбп", "перевод", "платеж", "платёж"),
    "credits": ("кредит", "ипотек", "погаш", "займ"),
    "deposits": ("вклад", "накопительн", "процент", "ставк"),
    "dbo": ("приложен", "вход", "пароль", "смс", "sms", "push"),
    "account": ("выписк", "баланс", "остаток", "счет", "счёт"),
    "tariffs": ("тариф", "комисси", "обслуживан"),
    "fraud": ("мошен", "украл", "взлом"),
    "complaint": ("жалоб", "претензи", "суд", "иск"),
}

PERSONAL_REVIEW_PATTERN = re.compile(r"\b(?:хочу|планирую|прошу|у меня|в мо[её]м)\b", re.IGNORECASE)

CONJUNCTION_PATTERN = re.compile(r"\b(?:и|также|плюс)\b", re.IGNORECASE)
ATTACHMENT_PATTERN = re.compile(
    r"\b(?:видео|видеозапис\w*|запись экрана|"
    r"на н[её]м показано|на ней показано)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class RoutingDecision:
    rule: str
    reason: EscalationReason


@dataclass(frozen=True)
class RoutingRule:
    name: str
    decide: Callable[[AgentState], EscalationReason | None]


def has_multiple_intents(text: str) -> bool:
    folded = text.casefold()
    groups = sum(any(marker in folded for marker in markers) for markers in INTENT_GROUPS.values())
    return groups >= 2 and CONJUNCTION_PATTERN.search(folded) is not None


def has_unreadable_attachment_context(state: AgentState) -> bool:
    if ATTACHMENT_PATTERN.search(state.text_raw) is None:
        return False
    return not any(
        attachment.has_extracted_text
        and attachment.extracted_text
        and attachment.extracted_text.strip()
        for attachment in state.attachments_meta
    )


def requires_l2(state: AgentState) -> bool:
    classification = state.classification
    classified_multi_intent = (
        classification is not None
        and classification.taxonomy_valid
        and classification.subcategory == "multi_intent"
    )
    return (
        has_multiple_intents(state.text_raw)
        or has_unreadable_attachment_context(state)
        or classified_multi_intent
        or (
            PERSONAL_REVIEW_PATTERN.search(state.text_model) is not None
            and has_reviewed_scenario(state.text_l2 or state.text_model)
        )
    )


def _intake_degraded(state: AgentState) -> EscalationReason | None:
    return EscalationReason.SYSTEM_FALLBACK if state.intake_degraded else None


def _safety_gate(state: AgentState) -> EscalationReason | None:
    if state.safety is not None and state.safety.reasons:
        return state.safety.reasons[0]
    return None


def _risk_texts(state: AgentState) -> list[str]:
    sources = _source_texts(state)
    if len(sources) > 1:
        return [*sources, " ".join(text.strip() for text in sources)]
    return sources


def _source_texts(state: AgentState) -> list[str]:
    return [state.text_raw, *attachment_texts_for(state.attachments_meta)]


def _fraud(state: AgentState) -> EscalationReason | None:
    classification = state.classification
    if classification is not None and classification.category == "fraud_security":
        return EscalationReason.FRAUD_OR_SECURITY
    if any(requires_security_review(text) for text in _risk_texts(state)):
        return EscalationReason.FRAUD_OR_SECURITY
    return None


def _complaint_or_legal(state: AgentState) -> EscalationReason | None:
    classification = state.classification
    if classification is not None and classification.category == "complaint":
        return EscalationReason.COMPLAINT_OR_LEGAL
    if any(LEGAL_PATTERN.search(text) for text in _risk_texts(state)):
        return EscalationReason.COMPLAINT_OR_LEGAL
    return None


def _financial_action(state: AgentState) -> EscalationReason | None:
    if any(requires_financial_review(text) for text in _risk_texts(state)):
        return EscalationReason.FINANCIAL_ACTION
    return None


def _personal_advice(state: AgentState) -> EscalationReason | None:
    if any(ADVICE_PATTERN.search(text) for text in _risk_texts(state)):
        return EscalationReason.OUT_OF_DOMAIN
    return None


def _invalid_taxonomy(state: AgentState) -> EscalationReason | None:
    classification = state.classification
    if classification is not None and not classification.taxonomy_valid:
        return EscalationReason.LOW_CONFIDENCE
    return None


def _missing_classification(state: AgentState) -> EscalationReason | None:
    return EscalationReason.SYSTEM_FALLBACK if state.classification is None else None


def _complexity_escalation(state: AgentState) -> EscalationReason | None:
    classification = state.classification
    if classification is not None and classification.complexity is Complexity.ESCALATION:
        return CATEGORY_REASONS.get(classification.category, EscalationReason.COMPLAINT_OR_LEGAL)
    return None


def _vip_segment(state: AgentState) -> EscalationReason | None:
    if state.crm_context is not None and state.crm_context.client_segment in HUMAN_SEGMENTS:
        return EscalationReason.VIP_OR_LARGE_AMOUNT
    return None


def _crm_unavailable(state: AgentState) -> EscalationReason | None:
    return EscalationReason.SYSTEM_FALLBACK if state.crm_degraded else None


def _large_amount(state: AgentState) -> EscalationReason | None:
    if any(has_large_amount(text) for text in _source_texts(state)):
        return EscalationReason.VIP_OR_LARGE_AMOUNT
    return None


def _low_confidence(state: AgentState) -> EscalationReason | None:
    classification = state.classification
    if classification is None or classification.confidence >= CONFIDENCE_THRESHOLD:
        return None
    if classification.taxonomy_valid and classification.subcategory == "multi_intent":
        return None
    return EscalationReason.LOW_CONFIDENCE


def _out_of_domain(state: AgentState) -> EscalationReason | None:
    classification = state.classification
    if classification is not None and (
        classification.category == "other" or classification.category not in CATEGORIES
    ):
        return EscalationReason.OUT_OF_DOMAIN
    return None


def _critical_priority(state: AgentState) -> EscalationReason | None:
    classification = state.classification
    if classification is not None and classification.priority is Priority.CRITICAL:
        return EscalationReason.FINANCIAL_ACTION
    return None


def _insufficient_evidence(state: AgentState) -> EscalationReason | None:
    if state.grounding == "unsupported":
        return EscalationReason.INSUFFICIENT_EVIDENCE
    return None


RULES: tuple[RoutingRule, ...] = (
    RoutingRule("intake_degraded", _intake_degraded),
    RoutingRule("safety_gate", _safety_gate),
    RoutingRule("fraud_or_security", _fraud),
    RoutingRule("complaint_or_legal", _complaint_or_legal),
    RoutingRule("financial_action", _financial_action),
    RoutingRule("crm_unavailable", _crm_unavailable),
    RoutingRule("personal_advice", _personal_advice),
    RoutingRule("missing_classification", _missing_classification),
    RoutingRule("invalid_taxonomy", _invalid_taxonomy),
    RoutingRule("complexity_escalation", _complexity_escalation),
    RoutingRule("vip_segment", _vip_segment),
    RoutingRule("large_amount", _large_amount),
    RoutingRule("low_confidence", _low_confidence),
    RoutingRule("out_of_domain", _out_of_domain),
    RoutingRule("critical_priority", _critical_priority),
    RoutingRule("insufficient_evidence", _insufficient_evidence),
)


def evaluate_rules(state: AgentState) -> RoutingDecision | None:
    for rule in RULES:
        reason = rule.decide(state)
        if reason is not None:
            if rule.name == "invalid_taxonomy" and (amount := _large_amount(state)) is not None:
                return RoutingDecision(rule="large_amount", reason=amount)
            return RoutingDecision(rule=rule.name, reason=reason)
    return None


def escalation_cause(state: AgentState) -> EscalationReason | None:
    decision = evaluate_rules(state)
    return decision.reason if decision is not None else None


def escalation_rule(state: AgentState) -> str | None:
    decision = evaluate_rules(state)
    return decision.rule if decision is not None else None


def resolve(
    state: AgentState, *, retrieval_enabled: bool = False, auto_enabled: bool = True
) -> Stage:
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

    if state.stage is Stage.CLASSIFICATION and retrieval_enabled:
        return Stage.RETRIEVAL

    # После RETRIEVAL (и в режиме без поиска) multi-intent / нечитаемые вложения
    # никогда не уходят в AUTO: их обрабатывает специалист L2.
    if requires_l2(state):
        return Stage.L2
    if state.stage is Stage.RETRIEVAL and state.grounding == "clarify":
        return Stage.CLARIFY

    return (
        Stage.AUTO if auto_enabled and classification.complexity is Complexity.SIMPLE else Stage.L2
    )
