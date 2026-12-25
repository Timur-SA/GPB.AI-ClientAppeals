"""Verified FAQ answers with document citations and the shared output guardrail."""

import os
from typing import TYPE_CHECKING, Literal

from pipeline.knowledge_documents import DOCUMENT_NAMES
from pipeline.retrieval.chunks import Chunk
from pydantic import BaseModel, ConfigDict, HttpUrl

if TYPE_CHECKING:
    from pipeline.DataModels import Classification
    from pipeline.output_guardrail import GuardrailVerdict


class VerifiedAnswer(BaseModel):
    """An answer built only from an admitted source chunk."""

    model_config = ConfigDict(frozen=True)

    chunk_id: str
    document: str
    section: str
    version: str
    date: str
    source_url: HttpUrl
    body: str
    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_rub: float = 0.0


def document_name(chunk: Chunk) -> str:
    key = chunk.chunk_id.split("-v", 1)[0]
    return DOCUMENT_NAMES.get(key, chunk.product)


def faq_body(chunk: Chunk) -> str | None:
    """Return the answer part of an FAQ chunk, or None for other documents."""
    if not chunk.chunk_id.startswith("faq-"):
        return None
    parts = chunk.text.split("\n\n", 2)
    if len(parts) != 3:
        return None
    heading, question, answer = (part.strip() for part in parts)
    if not heading or not question or not answer:
        return None
    return answer


def approved_body(chunk: Chunk) -> str | None:
    from pipeline.retrieval.verified_faq import reviewed_excerpt

    return faq_body(chunk) or reviewed_excerpt(chunk)


def format_citation(chunk: Chunk) -> str:
    return (
        f"Источник: {document_name(chunk)}, раздел «{chunk.section}», "
        f"версия {chunk.version}, дата {chunk.date.isoformat()}. {chunk.source_url}"
    )


def usage_cost_rub(prompt_tokens: int, completion_tokens: int) -> float:
    """Cost of an optional external LLM call; deterministic answers have zero tokens."""
    prompt_price = float(os.environ.get("LLM_PROMPT_RUB_PER_1K", "0"))
    completion_price = float(os.environ.get("LLM_COMPLETION_RUB_PER_1K", "0"))
    return round(
        prompt_tokens / 1000 * prompt_price + completion_tokens / 1000 * completion_price, 6
    )


def build_faq_answer(
    chunk: Chunk, *, prompt_tokens: int = 0, completion_tokens: int = 0
) -> VerifiedAnswer | None:
    body = approved_body(chunk)
    if body is None:
        return None
    text = f"{body}\n\n{format_citation(chunk)}"
    return VerifiedAnswer(
        chunk_id=chunk.chunk_id,
        document=document_name(chunk),
        section=chunk.section,
        version=chunk.version,
        date=chunk.date.isoformat(),
        source_url=chunk.source_url,
        body=body,
        text=text,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        cost_rub=usage_cost_rub(prompt_tokens, completion_tokens),
    )


def check_verified_answer(
    answer: VerifiedAnswer,
    source: Chunk,
    classification: Classification | None,
    *,
    auto_allowed: bool = True,
    grounding: Literal["supported", "clarify", "unsupported"] | None = "supported",
    selected_chunk_id: str | None = None,
    sensitive_values: tuple[str, ...] = (),
) -> GuardrailVerdict:
    """Check a deterministic FAQ answer with the shared rules-only guardrail.

    NoML mode skips only the external toxicity model; all deterministic checks
    of PR #34 (citations, quantities, PII, advice, financial actions, unsafe
    content) stay active.
    """
    from pipeline.output_guardrail import (
        GuardrailReason,
        GuardrailVerdict,
        ReplyCitation,
        ReplyContext,
        check_reply,
    )

    if not answer.text.strip() or not answer.body.strip():
        return GuardrailVerdict(GuardrailReason.INVALID_REPLY)
    expected_text = f"{answer.body}\n\n{format_citation(source)}"
    citation_matches = (
        answer.chunk_id == source.chunk_id
        and answer.document == document_name(source)
        and answer.section == source.section
        and answer.version == source.version
        and answer.date == source.date.isoformat()
        and str(answer.source_url) == str(source.source_url)
        and answer.text == expected_text
    )
    if not citation_matches or approved_body(source) is None:
        return GuardrailVerdict(GuardrailReason.SOURCE_MISMATCH)
    context = ReplyContext(
        classification=classification,
        auto_allowed=auto_allowed,
        grounding=grounding,
        selected_chunk_id=selected_chunk_id or source.chunk_id,
        sensitive_values=sensitive_values,
    )
    verdict = check_reply(
        answer.body,
        source,
        context,
        ReplyCitation.from_chunk(source),
        toxicity=None,
        model_toxicity=False,
    )
    if not verdict.allowed:
        return verdict
    if answer.body != approved_body(source):
        return GuardrailVerdict(GuardrailReason.SOURCE_MISMATCH)
    return verdict
