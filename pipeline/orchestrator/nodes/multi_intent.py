"""Узел декомпозиции мультиинтентного обращения и обработки каждого вопроса."""

from __future__ import annotations

import re
from typing import cast

from pipeline.DataModels import (
    AgentState,
    Classification,
    Complexity,
    EscalationReason,
    IntentResult,
    ResolutionType,
)
from pipeline.orchestrator.nodes.retrieval import RetrievalNode
from pipeline.orchestrator.policy import (
    auto_answer_ready,
    evaluate_rules,
    requires_l2,
)
from pipeline.orchestrator.splitting import RuleSplitter, Splitter
from pipeline.orchestrator.tools import ClassifyResult, ToolBox
from pipeline.retrieval.chunks import SearchResult
from pydantic import JsonValue

LEADING_CONNECTOR = re.compile(
    r"^\s*(?:(?:а|и)\s+)?(?:ещ[её]|также|кроме\s+(?:того|этого)|к\s+тому\s+же|"
    r"заодно|одновременно|кстати|дополнительно|вдобавок|плюс|"
    r"во-первых|во-вторых|в-третьих|в-четв[её]ртых|наконец)\b\s*,?\s*",
    re.IGNORECASE,
)


def _processing_text(text: str) -> str:
    cleaned = LEADING_CONNECTOR.sub("", text, count=1).strip()
    return cleaned or text.strip()


class MultiIntentNode:
    name = "multi_intent"
    is_stub = False
    requires = frozenset({"request_id", "client_id", "text_model", "classification"})
    writes = frozenset(
        {
            "intents",
            "retrieved_chunks",
            "grounding",
            "clarification",
            "evidence_excerpt",
            "answer",
            "reply_verified",
        }
    )
    allowed_tools = frozenset({"classify_request"})

    def __init__(
        self,
        tools: ToolBox,
        retrieval: RetrievalNode,
        splitter: Splitter | None = None,
        *,
        auto_enabled: bool = True,
    ) -> None:
        self.tools = tools
        self.retrieval = retrieval
        self.splitter = splitter or RuleSplitter()
        self.auto_enabled = auto_enabled

    def _l2_parts(self, state: AgentState, model_parts: tuple[str, ...]) -> list[str]:
        text_l2 = state.text_l2 or state.text_model
        if text_l2.strip() == state.text_model.strip():
            return list(model_parts)
        candidates = self.splitter.split(text_l2)
        if len(candidates.parts) == len(model_parts):
            return list(candidates.parts)
        rule_candidates = RuleSplitter().split(text_l2)
        if len(rule_candidates.parts) == len(model_parts):
            return list(rule_candidates.parts)
        return [text_l2, *("" for _ in model_parts[1:])]

    def _process_part(
        self,
        state: AgentState,
        index: int,
        part_model: str,
        part_l2: str,
    ) -> IntentResult:
        query_model = _processing_text(part_model)
        query_l2 = _processing_text(part_l2 or part_model)
        classified = cast(
            ClassifyResult,
            self.tools.invoke(
                "classify_request",
                {"text": query_model, "context": state.crm_context},
            ),
        )
        classification: Classification = classified.classification
        substate = state.model_copy(
            update={
                "text_raw": query_l2 or query_model,
                "text_model": query_model,
                "text_l2": query_l2 or query_model,
                "attachments_meta": [],
                "safety": None,
                "classification": classification,
                "resolved_question": None,
                "grounding": None,
                "clarification": None,
                "evidence_excerpt": None,
                "answer": None,
                "reply_verified": False,
                "retrieved_chunks": [],
                "intents": [],
            }
        )
        cause = evaluate_rules(substate)
        if cause is not None:
            return IntentResult(
                index=index,
                text_l2=part_l2,
                classification=classification,
                decision=ResolutionType.ESCALATED.value,
                reasons=[cause.reason.value],
            )
        if requires_l2(substate) or classification.complexity is not Complexity.SIMPLE:
            return IntentResult(
                index=index,
                text_l2=part_l2,
                classification=classification,
                decision=ResolutionType.L2.value,
                reasons=["request_validated"],
            )
        retrieved = self.retrieval(substate)
        if self.auto_enabled and auto_answer_ready(retrieved):
            return IntentResult(
                index=index,
                text_l2=part_l2,
                classification=classification,
                decision=ResolutionType.AUTO.value,
                reasons=["request_validated"],
                grounding="supported",
                answer=retrieved.answer,
                evidence_excerpt=retrieved.evidence_excerpt,
                retrieved_chunks=retrieved.retrieved_chunks,
            )
        if retrieved.grounding == "clarify":
            return IntentResult(
                index=index,
                text_l2=part_l2,
                classification=classification,
                decision=ResolutionType.CLARIFY.value,
                reasons=["clarification_required"],
                grounding="clarify",
                clarification=retrieved.clarification,
            )
        if retrieved.grounding == "unsupported":
            return IntentResult(
                index=index,
                text_l2=part_l2,
                classification=classification,
                decision=ResolutionType.ESCALATED.value,
                reasons=[EscalationReason.INSUFFICIENT_EVIDENCE.value],
                grounding="unsupported",
                retrieved_chunks=retrieved.retrieved_chunks,
            )
        return IntentResult(
            index=index,
            text_l2=part_l2,
            classification=classification,
            decision=ResolutionType.L2.value,
            reasons=["request_validated"],
            retrieved_chunks=retrieved.retrieved_chunks,
        )

    def __call__(self, state: AgentState) -> AgentState:
        split_result = self.splitter.split(state.text_model)
        if not split_result.is_multi:
            fallback = IntentResult(
                index=0,
                text_l2=state.text_l2 or state.text_model,
                classification=state.classification,
                decision=ResolutionType.L2.value,
                reasons=["request_validated"],
            )
            return state.model_copy(update={"intents": [fallback]})

        model_parts = split_result.parts
        l2_parts = self._l2_parts(state, model_parts)
        results = [
            self._process_part(state, index, part_model, l2_parts[index])
            for index, part_model in enumerate(model_parts)
        ]

        chunks: list[SearchResult] = []
        seen: set[str] = set()
        for intent in results:
            for hit in intent.retrieved_chunks:
                chunk_id = hit.chunk.chunk_id
                if chunk_id not in seen:
                    seen.add(chunk_id)
                    chunks.append(hit)

        has_escalated = any(intent.decision == ResolutionType.ESCALATED.value for intent in results)
        has_l2 = any(intent.decision == ResolutionType.L2.value for intent in results)
        clarifications = [
            intent.clarification
            for intent in results
            if intent.decision == ResolutionType.CLARIFY.value and intent.clarification
        ]
        all_auto = all(intent.decision == ResolutionType.AUTO.value for intent in results)
        grounding = (
            "clarify" if clarifications and not (has_escalated or has_l2 or all_auto) else None
        )
        updates: dict[str, object] = {
            "intents": results,
            "retrieved_chunks": chunks,
            "grounding": grounding,
            "clarification": "\n".join(clarifications) if clarifications else None,
            "evidence_excerpt": None,
            "answer": results[0].answer if all_auto and results else None,
            "reply_verified": bool(all_auto and all(i.answer is not None for i in results)),
        }
        return state.model_copy(update=updates)

    def describe(self, state: AgentState) -> dict[str, JsonValue]:
        return {
            "n_intents": len(state.intents),
            "intents": [
                {
                    "index": intent.index,
                    "category": intent.classification.category if intent.classification else None,
                    "subcategory": intent.classification.subcategory
                    if intent.classification
                    else None,
                    "decision": intent.decision,
                    "reasons": [*intent.reasons],
                    "grounding": intent.grounding,
                    "source_chunk_id": (
                        intent.answer.chunk_id
                        if intent.answer
                        else (
                            intent.retrieved_chunks[0].chunk.chunk_id
                            if intent.retrieved_chunks
                            else None
                        )
                    ),
                }
                for intent in state.intents
            ],
        }
