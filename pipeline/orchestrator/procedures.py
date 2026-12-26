"""Retrieve and independently admit each supporting procedure before assembly."""

from math import isfinite
from typing import cast

from pipeline.answers import build_faq_answer, check_verified_answer
from pipeline.DataModels import AgentState, IntentResult, Stage
from pipeline.l2.entities import redact_residual_numbers
from pipeline.orchestrator.tasks import ASPECT, Task, applicable_task
from pipeline.orchestrator.tools import SearchResponse, ToolBox
from pipeline.retrieval.answerability import Answerability
from pipeline.retrieval.chunks import Chunk, SearchResult
from pipeline.retrieval.constraints import covers_quantitative_constraints
from pipeline.retrieval.handbook import units
from pipeline.retrieval.reranker import Reranker


def checked_parts(state: AgentState, task: Task, hits: list[SearchResult]) -> list[IntentResult]:
    if len(hits) != len(task.needs):
        return []
    parts = []
    for index, (need, hit) in enumerate(zip(task.needs, hits, strict=True)):
        source = units()[need]
        if (
            source != hit.chunk
            or not hit.constraints_satisfied
            or hit.answerability_score is None
            or not 0 < hit.answerability_score <= 1
            or hit.reranker_score is None
            or not isfinite(hit.reranker_score)
            or not covers_quantitative_constraints(state.text_raw, source)
        ):
            return []
        answer = build_faq_answer(source)
        if (
            answer is None
            or not check_verified_answer(
                answer,
                source,
                state.classification,
                sensitive_values=tuple(state.mask_map.values()),
            ).allowed
        ):
            return []
        parts.append(
            IntentResult(
                index=index,
                classification=state.classification,
                decision="auto",
                reasons=["request_validated"],
                grounding="supported",
                answer=answer,
                evidence_excerpt=source.text,
                retrieved_chunks=[hit],
            )
        )
    return parts


def complete(state: AgentState) -> bool:
    task = applicable_task(state)
    if state.stage is Stage.AUTO:
        threshold = next(
            (
                e.details.get("answerability_threshold")
                for e in state.trace
                if e.node is Stage.RETRIEVAL
            ),
            None,
        )
        if (
            not isinstance(threshold, float)
            or not 0 < threshold < 1
            or any(
                h.answerability_score is None or h.answerability_score < threshold
                for h in state.retrieved_chunks
            )
        ):
            return False
    return bool(
        task
        and state.intents
        and state.intents == checked_parts(state, task, state.retrieved_chunks)
        and state.answer == state.intents[0].answer
        and state.evidence_excerpt == state.intents[0].evidence_excerpt
    )


def prove(
    state: AgentState,
    task: Task,
    tools: ToolBox,
    version: str,
    corpus: dict[str, Chunk],
    reranker: Reranker,
    head: Answerability,
) -> AgentState:
    catalog = units()
    ids = frozenset(c.chunk_id for c in catalog.values())
    hits: list[SearchResult] = []
    # A semantic challenger sees only the masked original and all units. It
    # must independently agree on the primary problem. A single requirement
    # is admitted directly on that input. A compound has no single sufficient
    # passage, so every required fact is retrieved and admitted separately.
    original = redact_residual_numbers(state.text_model)
    questions = (
        [(None, original), *((n, ASPECT[n]) for n in task.needs)]
        if len(task.needs) > 1
        else [(task.needs[0], original)]
    )
    for need, query in questions:
        result = cast(
            SearchResponse,
            tools.invoke(
                "search_knowledge_base",
                {"text": query, "products": None, "version": version, "chunk_ids": ids},
            ),
        )
        if not result.hits or any(
            hit.chunk.version != version
            or hit.chunk.chunk_id not in ids
            or corpus.get(hit.chunk.chunk_id) != hit.chunk
            for hit in result.hits
        ):
            break
        scores = reranker.score(query, [hit.chunk.text for hit in result.hits])
        if len(scores) != len(result.hits) or not all(isfinite(s) for s in scores):
            raise ValueError("Invalid evidence ranking")
        best = max(range(len(scores)), key=scores.__getitem__)
        hit = result.hits[best]
        if scores.count(scores[best]) != 1 or hit.chunk != catalog[need or task.needs[0]]:
            break
        if need is None:
            continue
        score = head.score(query, scores[best], result.query_vector, result.encoder_identity)
        if not 0 <= score <= 1 or not 0 < head.threshold < 1:
            raise ValueError("Invalid admission score")
        if not score >= head.threshold or not covers_quantitative_constraints(query, hit.chunk):
            break
        hits.append(
            hit.model_copy(
                update={
                    "answerability_score": score,
                    "reranker_score": scores[best],
                    "constraints_satisfied": True,
                }
            )
        )
    parts = checked_parts(state, task, hits)
    if not parts:
        return state.model_copy(
            update={
                "grounding": "unsupported",
                "retrieved_chunks": [],
                "answer": None,
                "evidence_excerpt": None,
                "intents": [],
                "reply_verified": False,
            }
        )
    return state.model_copy(
        update={
            "grounding": "supported",
            "retrieved_chunks": hits,
            "answer": parts[0].answer,
            "evidence_excerpt": parts[0].evidence_excerpt,
            "intents": parts,
            "reply_verified": True,
        }
    )
