"""Allow-listed route telemetry. Never export input, draft, mask map or CRM fields."""

from typing import cast

from pipeline.DataModels import AgentState, Complexity, Stage, TraceStatus
from pipeline.orchestrator.policy import (
    PERSONAL_REVIEW_PATTERN,
    RULES,
    escalation_rule,
    faq_context_block,
    global_decision,
    is_individual_calculation,
    requires_l2,
)
from pipeline.retrieval.verified_faq import live_candidate, match_card
from pydantic import JsonValue


def faq_diagnostic(state: AgentState, *, auto_enabled: bool) -> JsonValue:
    label = state.classification
    retrieval = next((e.details for e in state.trace if e.node is Stage.RETRIEVAL), {})
    threshold = retrieval.get("answerability_threshold")
    first = state.retrieved_chunks[0] if state.retrieved_chunks else None
    # Nested searches appear in multi_intent tool calls. Their top score
    # cannot stand for admission of the entire request.
    score = first.answerability_score if first and not state.intents else None
    searches = 0
    for event in state.trace:
        calls = event.details.get("tool_calls")
        if isinstance(calls, list):
            searches += sum(
                isinstance(call, dict)
                and call.get("name") == "search_knowledge_base"
                and call.get("status") == "ok"
                for call in calls
            )
    admitted = bool(
        first
        and first.constraints_satisfied
        and score is not None
        and isinstance(threshold, (float, int))
        and score >= threshold
    )
    flags = []
    if any(e.status is TraceStatus.ERROR for e in state.trace):
        flags.append("node_failure")
    for rule in RULES:
        if rule.name == "missing_classification" and not any(
            e.node is Stage.CLASSIFICATION for e in state.trace
        ):
            continue
        if rule.decide(state) is not None:
            flags.append(rule.name)
    if not auto_enabled:
        flags.append("profile_disabled")
    if state.has_sensitive_data:
        flags.append("sensitive_data")
    if state.attachments_meta:
        flags.append("attachment")
    if label:
        if label.source != "sklearn":
            flags.append("classifier_unavailable")
        if scope := faq_context_block(state):
            flags.append(scope)
        if not state.intents and label.complexity is Complexity.COMPLEX:
            flags.append("complex")
        if is_individual_calculation(state.text_model) or PERSONAL_REVIEW_PATTERN.search(
            state.text_model
        ):
            flags.append("personal_review")
        elif not state.intents and requires_l2(state):
            flags.append("requires_l2")
    for part in state.intents:
        if part.decision != "auto":
            flags.append(f"intent_{part.index}_{part.decision}")
    if state.grounding == "clarify":
        flags.append("clarification_required")
    guardrail = "passed" if state.reply_verified else "not_run"
    if state.grounding == "unsupported":
        if not first:
            flags.append("no_source")
        if first and first.constraints_satisfied is False:
            flags.append("quantitative_constraints")
        if score is not None and isinstance(threshold, (float, int)) and score < threshold:
            flags.append("answerability")
        elif first and first.constraints_satisfied is True and score is not None:
            flags.append("guardrail")
            guardrail = "rejected"
    pending = state.ticket_status == "queued"
    if pending:
        flags.append("pending_delivery")
        guardrail = "pending"
    elif state.grounding == "supported" and not state.answer:
        flags.append("no_verified_faq")
    if state.decision == "escalated":
        # Reproduce the graph's stage order. Global rules take precedence at
        # classification, while a safety block can finish before classification.
        previous = state.trace[-1] if state.trace else None
        early = (
            global_decision(state) if previous and previous.node == Stage.CLASSIFICATION else None
        )
        reason = (
            early.rule
            if early and previous and previous.status is TraceStatus.OK
            else escalation_rule(state)
        )
        if reason == "insufficient_evidence":
            reason = next(
                (
                    x
                    for x in ("no_source", "quantitative_constraints", "answerability", "guardrail")
                    if x in flags
                ),
                reason,
            )
        if reason:
            flags.insert(0, reason)
    incomplete = any(part.decision != "auto" for part in state.intents) or bool(
        retrieval and not state.answer and not pending
    )
    if incomplete:
        flags.append("incomplete_coverage")
    if state.reply_sent:
        flags = []
    elif not flags:
        flags.append(state.decision)
    card = (
        live_candidate(state.text_raw, label, first.chunk)
        if pending and first
        else match_card(state.text_raw, label)
    )
    return cast(
        JsonValue,
        {
            "request_id": state.request_id,
            "procedure": retrieval.get("procedure"),
            "evidence_ids": [h.chunk.chunk_id for h in state.retrieved_chunks]
            if state.reply_sent
            else [],
            "part_scores": [h.answerability_score for h in state.retrieved_chunks]
            if state.reply_sent
            else [],
            "faq_scenario": next(
                (
                    e.details.get("faq_scenario")
                    for e in state.trace
                    if e.node is Stage.CLASSIFICATION
                ),
                None,
            ),
            "classification": label.model_dump(
                mode="json", include={"category", "subcategory", "complexity", "priority", "source"}
            )
            if label
            else None,
            "category_confidence": label.confidence if label else None,
            "crm_status": "degraded"
            if state.crm_degraded
            else ("available" if state.crm_context else "missing"),
            "safety_flags": [r.value for r in state.safety.reasons] if state.safety else [],
            "first_blocking_gate": flags[0] if flags else None,
            "all_blocking_flags": list(dict.fromkeys(flags)),
            "retrieval_source_id": first.chunk.chunk_id if first else None,
            "faq_id": card.faq_id
            if card
            and (pending or (state.answer and card.source_chunk_id == state.answer.chunk_id))
            else None,
            "eligible_before_retrieval": auto_enabled
            and retrieval.get("eligible_before_retrieval") is True,
            "direct_card": retrieval.get("direct_card") is True,
            "search_count": searches,
            "search_admitted": admitted if score is not None else None,
            "intent_count": len(state.intents),
            "answerability_score": score,
            "answerability_threshold": threshold,
            "cache_hit_type": state.cache_layer,
            "guardrail_result": guardrail,
            "resolution_type": state.decision,
            "delivery_status": "sent" if state.reply_sent else state.ticket_status or "not_sent",
        },
    )
