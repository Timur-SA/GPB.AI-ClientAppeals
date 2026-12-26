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
    ResolutionType,
    Stage,
    TraceStatus,
)
from pipeline.orchestrator.entities import has_large_amount
from pipeline.orchestrator.procedures import complete
from pipeline.orchestrator.routing_rules import requires_financial_review, requires_security_review
from pipeline.orchestrator.splitting import RuleSplitter, Splitter
from pipeline.retrieval.verified_faq import (
    exact_question,
    live_candidate,
    match_card,
    question_core,
)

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
    r"\b(?:жалоб\w*|пожалова(?:ться|лся|лась|лось|лись|вшись)|"
    r"пожалу(?:юсь|ешься|ется|емся|етесь|ются|йся|йтесь)|"
    r"претензи\w*|суд(?:а|у|ом|е|ы|ов|ам|ами|ах)?|"
    r"иск(?:а|у|ом|е|и|ов|ам|ами|ах)?|юрист\w*|угроз\w*|угрож\w*|"
    r"роспотреб\w*|прокуратур\w*|законодательств\w*)\b|по закону",
    re.IGNORECASE,
)
ADVICE_PATTERN = re.compile(
    r"\b(?:посоветуйте|стоит ли|что выгоднее|"
    r"(?:како[йе]|какую)\s+(?:мне\s+)?(?:вклад|депозит|кредит|ипотеку|карту|накопительный сч[её]т)"
    r"\s+(?:(?:для меня|мне|будет)\s+){0,3}(?:выгоднее|лучше|выбрать|подойд[её]т)|"
    r"(?:порекомендуйте|подберите)\s+(?:мне\s+)?(?:вклад|депозит|кредит|карту)|"
    r"налогов\w* консультац\w*|юридическ\w* консультац\w*|"
    r"финансов\w* консультац\w*)\b",
    re.IGNORECASE,
)
INTENT_GROUPS: dict[str, tuple[str, ...]] = {
    "cards": ("карт",),
    "payments": ("сбп", "перевод", "платеж", "платёж"),
    "credits": ("кредит", "ипотек", "погаш", "займ"),
    "deposits": ("вклад", "накопительн", "процент", "ставк"),
    "account": ("выписк", "баланс", "остаток", "счет", "счёт"),
    "tariffs": ("тариф", "комисси", "обслуживан"),
    "fraud": ("мошен", "украл", "взлом"),
    "complaint": ("жалоб", "претензи", "суд", "иск"),
}

# Узкий паттерн для персональных сценариев, где нужен ручной разбор L2.
# Общие формулировки вроде «хочу открыть вклад» больше не блокируют Auto.
PERSONAL_REVIEW_PATTERN = re.compile(
    r"\b(?:хочу\s+(?:снять|закрыть|расторгнуть)|планирую\s+(?:снять|закрыть)|"
    r"досрочн\w*\s+(?:погас\w*|закрыт\w*|снят\w*)|в мо[её]м\s+(?:случае|договоре))\b",
    re.IGNORECASE,
)
INDIVIDUAL_CALCULATION_PATTERN = re.compile(
    r"\b(?:рассчит\w*|посчит\w*|подсчит\w*|вычисл\w*|начисл\w*)\b"
    r"|\bсколько\s+(?:я\s+|мне\s+)?(?:получу|получится|начислят|начислено|положено|"
    r"будет|составит|заработаю|выйдет)\b"
    r"|\bкакая\s+(?:будет\s+|получится\s+)?сумма\b"
    r"|\bкакой\s+(?:будет\s+)?(?:ежемесячн\w*\s+)?(?:доход|процент\w*|платеж|платёж)\b"
    r"[^.!?\n]{0,40}\b(?:я|мне|получу|получится|составит)\b"
    r"|\bсколько\s+(?:мне\s+)?(?:нужно|надо|прид[её]тся|платить|внести)\b"
    r"|\bиндивидуальн\w*\s+расч[её]т\w*\b",
    re.IGNORECASE,
)


def is_individual_calculation(text: str) -> bool:
    return INDIVIDUAL_CALCULATION_PATTERN.search(text) is not None


CONJUNCTION_PATTERN = re.compile(r"\b(?:и|также|плюс)\b", re.IGNORECASE)
QUESTION_START = re.compile(
    r"\b(?:как(?:о[йем]|ая|ие|ую|ов[аы]?)?|сколько|где|когда|почему|можно ли|хочу узнать)\b",
    re.IGNORECASE,
)
_INDEPENDENT_QUESTION = re.compile(
    r"\b(?:и|а|также|плюс|еще|ещё)\s+(?=" + QUESTION_START.pattern + r")",
    re.IGNORECASE,
)
_QUESTION_INTRO = re.compile(
    r"^\s*(?:как (?:узнать|посмотреть|выяснить|проверить|уточнить)|"
    r"подскажите|расскажите|скажите|хочу узнать)\s*,\s*",
    re.IGNORECASE,
)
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


def _intent_groups(text: str) -> frozenset[str]:
    folded = text.casefold().replace("ё", "е")
    return frozenset(
        name
        for name, markers in INTENT_GROUPS.items()
        if any(re.search(rf"\b{re.escape(marker.replace('ё', 'е'))}", folded) for marker in markers)
    )


def has_multiple_intents(text: str) -> bool:
    folded = text.casefold().replace("ё", "е")
    # A single retrieved passage may answer only the first of two requests,
    # even when both belong to the same product.
    parts = [_QUESTION_INTRO.sub("", part) for part in re.split(r"[?;\n.!]+", folded)]
    questions = [
        clause for part in parts for clause in _INDEPENDENT_QUESTION.sub(",", part).split(",")
    ]
    question_clauses = [part for part in questions if QUESTION_START.search(part)]
    if len(question_clauses) >= 2:
        groups = set().union(*(_intent_groups(part) for part in question_clauses))
        if len(groups) >= 2:
            return True
    if sum(bool(re.search(r"\w", part)) for part in folded.split("?")[:-1]) >= 2:
        return True
    if len(_intent_groups(folded)) < 2:
        return False
    if CONJUNCTION_PATTERN.search(folded):
        return True
    topics = {_intent_groups(part) for part in re.split(r"[?;\n]+", folded)}
    return len(topics - {frozenset()}) > 1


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
        (
            has_multiple_intents("\n".join(_source_texts(state)))
            and (
                not classifier_allows_auto(state)
                or match_card(state.text_raw, classification) is None
            )
        )
        or has_unreadable_attachment_context(state)
        or classified_multi_intent
        or is_individual_calculation(state.text_model)
        or PERSONAL_REVIEW_PATTERN.search(state.text_model) is not None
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
    if state.crm_degraded or (
        state.crm_context and state.crm_context.client_segment is ClientSegment.UNKNOWN
    ):
        return EscalationReason.SYSTEM_FALLBACK
    return None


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
    if any(event.status is TraceStatus.ERROR for event in state.trace):
        return RoutingDecision("node_failure", EscalationReason.SYSTEM_FALLBACK)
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


def faq_context_block(state: AgentState) -> str | None:
    """Apply the same scope veto before a cache hit, direct answer or live job."""
    label = state.classification
    if label is None:
        return None
    crm = state.crm_context
    equivalent = (
        not exact_question(state.text_raw) and match_card(state.text_raw, label) is not None
    )
    if equivalent:
        if state.is_followup or state.history:
            return "ambiguous_followup"
        if state.mask_map or state.resolved_question:
            return "modified_question"
    if (
        crm
        and (equivalent or label.category in {"cards", "payments_transfers"})
        and (
            crm.client_segment is ClientSegment.SME
            or any(
                p.casefold().strip().startswith(("business_", "sme_")) for p in crm.active_products
            )
        )
    ):
        return "retail_product_mismatch"
    # Escalated and pending messages are deliberately absent from model history.
    # Absence of a visible conflict cannot prove safe access or retail SBP terms.
    if state.is_followup or state.history:
        card = match_card(question_core(state.text_raw), label)
        if label.subcategory in {"card_blocked", "sbp_limit"} or (
            card and card.faq_id == "login_sms"
        ):
            return "ambiguous_followup"
    return None


def classifier_allows_auto(state: AgentState) -> bool:
    classification = state.classification
    return (
        classification is not None
        and classification.source == "sklearn"
        and classification.taxonomy_valid
        and classification.confidence >= CONFIDENCE_THRESHOLD
        and not state.attachments_meta
        and not state.has_sensitive_data
        and faq_context_block(state) is None
    )


def auto_answer_ready(state: AgentState) -> bool:
    """Each answer component requires an admitted and independently verified source."""
    if (
        not classifier_allows_auto(state)
        or state.grounding != "supported"
        or not state.reply_verified
        or state.answer is None
    ):
        return False
    if state.intents:
        return evaluate_rules(state) is None and complete(state)
    if len(state.retrieved_chunks) != 1:
        return False
    chunk = state.retrieved_chunks[0].chunk
    return (
        (card := match_card(state.text_raw, state.classification)) is not None
        and (
            exact_question(state.text_raw)
            or state.retrieved_chunks[0].answerability_score is not None
        )
        and card.supports(state.text_raw, chunk)
        and state.answer.chunk_id == chunk.chunk_id
        and state.evidence_excerpt == chunk.text
    )


GLOBAL_RULE_NAMES = frozenset(
    {
        "intake_degraded",
        "safety_gate",
        "missing_classification",
        "vip_segment",
        "crm_unavailable",
    }
)


def global_decision(state: AgentState) -> RoutingDecision | None:
    """Client-level gates evaluated before decomposition or local routing."""
    for rule in RULES:
        if rule.name in GLOBAL_RULE_NAMES and (reason := rule.decide(state)) is not None:
            return RoutingDecision(rule.name, reason)
    return None


def global_escalation_cause(state: AgentState) -> EscalationReason | None:
    decision = global_decision(state)
    return decision.reason if decision else None


def is_multi_intent_request(state: AgentState, splitter: Splitter | None = None) -> bool:
    if not state.text_model.strip():
        return False
    if classifier_allows_auto(state) and match_card(state.text_raw, state.classification):
        # An approved utterance can ask for several inseparable facts from one source.
        return False
    return (splitter or RuleSplitter()).split(state.text_model).is_multi


def resolve(
    state: AgentState,
    *,
    retrieval_enabled: bool = False,
    auto_enabled: bool = True,
    clarify_enabled: bool = False,
    splitter: Splitter | None = None,
    generation_enabled: bool = False,
) -> Stage:
    if state.stage is Stage.INTAKE:
        return Stage.CRM
    if state.stage is Stage.CRM:
        return Stage.SAFETY
    if state.stage is Stage.SAFETY:
        if state.safety is not None and state.safety.blocks:
            return Stage.ESCALATED
        return Stage.CLASSIFICATION

    if state.stage is Stage.CLASSIFICATION:
        if global_escalation_cause(state) is not None:
            return Stage.ESCALATED
        if (
            retrieval_enabled
            and splitter is not None
            and state.classification is not None
            and is_multi_intent_request(state, splitter)
        ):
            return Stage.MULTI_INTENT

    if state.stage is Stage.MULTI_INTENT:
        if not state.intents:
            return Stage.L2
        if any(i.decision == ResolutionType.ESCALATED.value for i in state.intents):
            return Stage.ESCALATED
        if escalation_cause(state) is not None:
            return Stage.ESCALATED
        if any(i.decision == ResolutionType.L2.value for i in state.intents):
            return Stage.L2
        if any(i.decision == ResolutionType.CLARIFY.value for i in state.intents):
            # Only a standalone limit question can be resumed on the next turn.
            # Keep the whole compound request in one specialist ticket.
            return Stage.L2
        if all(i.decision == ResolutionType.AUTO.value for i in state.intents):
            return Stage.AUTO if auto_enabled and classifier_allows_auto(state) else Stage.L2
        return Stage.L2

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

    if (
        auto_enabled
        and classifier_allows_auto(state)
        and classification.complexity is Complexity.SIMPLE
    ):
        if auto_answer_ready(state):
            return Stage.AUTO
        if (
            generation_enabled
            and not state.inline
            and state.grounding == "supported"
            and len(state.retrieved_chunks) == 1
            and not state.mask_map
            and live_candidate(state.text_raw, classification, state.retrieved_chunks[0].chunk)
            and classification.taxonomy_valid
        ):
            return Stage.AUTO
    return Stage.L2
