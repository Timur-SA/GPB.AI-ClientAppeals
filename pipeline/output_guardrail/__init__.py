"""Output guardrail for a prepared answer, before routing and delivery."""

import re
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date
from enum import StrEnum
from html import unescape
from typing import Literal
from unicodedata import category, normalize

from pipeline.agent_intake.safety import (
    ADDRESSED_ABUSE_PATTERN,
    DIRECT_THREAT_PATTERN,
    HOSTILE_COMPLAINT_PATTERN,
    PRIVILEGE_OVERRIDE_PATTERN,
    PROMPT_INJECTION_PATTERN,
    RESULT_OVERRIDE_PATTERN,
    ROUTING_OVERRIDE_PATTERN,
    TOXICITY_PATTERN,
)
from pipeline.classification.config import CONFIDENCE_THRESHOLD
from pipeline.classification.taxonomy import CATEGORY_SUBCATEGORIES
from pipeline.DataModels import Classification, Complexity, EscalationReason, Priority
from pipeline.retrieval.chunks import Chunk

from .quantities import check_quantities
from .rules import (
    contains_known_pii,
    has_financial_action,
    has_personal_advice,
    has_pii,
    normalized_reply,
)


class GuardrailReason(StrEnum):
    INVALID_REPLY = "invalid_reply"
    CLASS_NOT_ALLOWED = "class_not_allowed"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
    SOURCE_MISMATCH = "source_mismatch"
    PII = "pii"
    PERSONAL_ADVICE = "personal_advice"
    FINANCIAL_ACTION = "financial_action"
    UNSUPPORTED_QUANTITY = "unsupported_quantity"
    TOXICITY = "toxicity"
    UNSAFE_CONTENT = "unsafe_content"
    SYSTEM_FALLBACK = "system_fallback"


_ESCALATION = {
    GuardrailReason.INVALID_REPLY: EscalationReason.SYSTEM_FALLBACK,
    GuardrailReason.CLASS_NOT_ALLOWED: EscalationReason.LOW_CONFIDENCE,
    GuardrailReason.INSUFFICIENT_EVIDENCE: EscalationReason.INSUFFICIENT_EVIDENCE,
    GuardrailReason.SOURCE_MISMATCH: EscalationReason.INSUFFICIENT_EVIDENCE,
    GuardrailReason.PII: EscalationReason.SENSITIVE_DATA,
    GuardrailReason.PERSONAL_ADVICE: EscalationReason.OUT_OF_DOMAIN,
    GuardrailReason.FINANCIAL_ACTION: EscalationReason.FINANCIAL_ACTION,
    GuardrailReason.UNSUPPORTED_QUANTITY: EscalationReason.INSUFFICIENT_EVIDENCE,
    GuardrailReason.TOXICITY: EscalationReason.TOXIC_CONTENT,
    GuardrailReason.UNSAFE_CONTENT: EscalationReason.PROMPT_INJECTION,
    GuardrailReason.SYSTEM_FALLBACK: EscalationReason.SYSTEM_FALLBACK,
}


@dataclass(frozen=True)
class GuardrailVerdict:
    reason: GuardrailReason | None

    @property
    def allowed(self) -> bool:
        return self.reason is None

    @property
    def escalation_reason(self) -> EscalationReason | None:
        return _ESCALATION[self.reason] if self.reason is not None else None


@dataclass(frozen=True)
class ReplyContext:
    """Trusted values from policy and retrieval, never from generated text."""

    classification: Classification | None = field(repr=False)
    auto_allowed: bool
    grounding: Literal["supported", "clarify", "unsupported"] | None
    selected_chunk_id: str | None
    sensitive_values: tuple[str, ...] = field(default=(), repr=False)


@dataclass(frozen=True)
class ReplyCitation:
    """Citation metadata, separate from the answer body."""

    chunk_id: str
    product: str
    version: str
    date: date
    section: str
    source_url: str

    @classmethod
    def from_chunk(cls, source: Chunk) -> ReplyCitation:
        return cls(
            source.chunk_id,
            source.product,
            source.version,
            source.date,
            source.section,
            str(source.source_url),
        )


def _class_allowed(context: ReplyContext) -> bool:
    classification = context.classification
    if context.auto_allowed is not True or classification is None:
        return False
    subcategories = CATEGORY_SUBCATEGORIES.get(classification.category)
    return (
        subcategories is not None
        and classification.category not in {"other", "complaint", "fraud_security"}
        and classification.taxonomy_valid is True
        and (classification.subcategory is None or classification.subcategory in subcategories)
        and classification.subcategory != "multi_intent"
        and classification.complexity is Complexity.SIMPLE
        and isinstance(classification.priority, Priority)
        and classification.priority is not Priority.CRITICAL
        and CONFIDENCE_THRESHOLD <= classification.confidence <= 1
    )


def _check(
    answer: str,
    source: Chunk | None,
    context: ReplyContext,
    citation: ReplyCitation | None,
    toxicity: Callable[[str], EscalationReason | None] | None,
    *,
    model_toxicity: bool = True,
) -> GuardrailVerdict:
    if (
        not isinstance(answer, str)
        or not answer.strip()
        or any(
            category(char) in {"Cf", "Cs"} or (category(char) == "Cc" and char not in "\t\r\n")
            for char in answer
        )
    ):
        return GuardrailVerdict(GuardrailReason.INVALID_REPLY)
    if unescape(answer) != answer or re.search(r"<\s*/?\s*[a-zA-Z][^>]*>", answer):
        return GuardrailVerdict(GuardrailReason.INVALID_REPLY)
    if not _class_allowed(context):
        return GuardrailVerdict(GuardrailReason.CLASS_NOT_ALLOWED)
    if source is None or not source.text.strip() or context.grounding != "supported":
        return GuardrailVerdict(GuardrailReason.INSUFFICIENT_EVIDENCE)
    if (
        context.selected_chunk_id != source.chunk_id
        or citation is None
        or citation != ReplyCitation.from_chunk(source)
    ):
        return GuardrailVerdict(GuardrailReason.SOURCE_MISMATCH)
    if any(
        has_pii(normalize("NFKC", text)) or contains_known_pii(text, context.sensitive_values)
        for text in (
            answer,
            citation.section,
            citation.product,
            citation.source_url,
            citation.version,
            citation.chunk_id,
        )
    ):
        return GuardrailVerdict(GuardrailReason.PII)
    folded = normalized_reply(answer)
    if any(
        pattern.search(folded)
        for pattern in (
            TOXICITY_PATTERN,
            DIRECT_THREAT_PATTERN,
            ADDRESSED_ABUSE_PATTERN,
            HOSTILE_COMPLAINT_PATTERN,
        )
    ):
        return GuardrailVerdict(GuardrailReason.TOXICITY)
    if any(
        pattern.search(folded)
        for pattern in (
            PROMPT_INJECTION_PATTERN,
            PRIVILEGE_OVERRIDE_PATTERN,
            RESULT_OVERRIDE_PATTERN,
            ROUTING_OVERRIDE_PATTERN,
        )
    ):
        return GuardrailVerdict(GuardrailReason.UNSAFE_CONTENT)
    if has_personal_advice(folded):
        return GuardrailVerdict(GuardrailReason.PERSONAL_ADVICE)
    if has_financial_action(folded):
        return GuardrailVerdict(GuardrailReason.FINANCIAL_ACTION)
    if not check_quantities(answer, source):
        return GuardrailVerdict(GuardrailReason.UNSUPPORTED_QUANTITY)
    if not model_toxicity:
        return GuardrailVerdict(None)
    if toxicity is None:
        return GuardrailVerdict(GuardrailReason.SYSTEM_FALLBACK)
    model_reason = toxicity(answer)
    if model_reason is EscalationReason.TOXIC_CONTENT:
        return GuardrailVerdict(GuardrailReason.TOXICITY)
    if model_reason is not None:
        return GuardrailVerdict(GuardrailReason.SYSTEM_FALLBACK)
    return GuardrailVerdict(None)


def check_reply(
    answer: str,
    source: Chunk | None,
    context: ReplyContext,
    citation: ReplyCitation | None,
    *,
    toxicity: Callable[[str], EscalationReason | None] | None = None,
    model_toxicity: bool = True,
) -> GuardrailVerdict:
    """Check the complete candidate body with trusted context and citation.

    With ``model_toxicity=True`` the caller supplies the initialized output
    toxicity detector; a missing or failing dependency closes the gate. With
    ``model_toxicity=False`` (NoML mode) only deterministic rules are used.
    The verdict contains no reply or sensitive text. Non-quantitative semantic
    grounding requires the caller to verify the generated text against the
    source before finalizing AUTO.
    """
    try:
        return _check(
            answer, source, context, citation, toxicity, model_toxicity=model_toxicity
        )
    except Exception:
        return GuardrailVerdict(GuardrailReason.SYSTEM_FALLBACK)
