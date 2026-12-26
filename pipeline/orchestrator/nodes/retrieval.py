import logging
import re
from math import isfinite
from typing import cast

from pipeline.answers import build_faq_answer, check_verified_answer
from pipeline.DataModels import AgentState, Complexity
from pipeline.l2.entities import redact_residual_numbers
from pipeline.orchestrator.clarification import is_card_limit_question
from pipeline.orchestrator.policy import classifier_allows_auto, evaluate_rules, requires_l2
from pipeline.orchestrator.procedures import prove
from pipeline.orchestrator.tasks import applicable_task
from pipeline.orchestrator.tools import SearchResponse, ToolBox
from pipeline.retrieval.answerability import Answerability
from pipeline.retrieval.chunks import Chunk, SearchResult
from pipeline.retrieval.constraints import covers_quantitative_constraints
from pipeline.retrieval.faq_cache import FAQCache
from pipeline.retrieval.reranker import Reranker
from pipeline.retrieval.verified_faq import exact_question, match_card, normalize_question
from pydantic import JsonValue

# В GPB-45 отдельные документы уточняют продукт внутри категории классификатора.
PRODUCT_GROUPS = {
    "cards": frozenset({"cards", "credit_cards", "debit_cards"}),
    "deposits": frozenset({"deposits", "savings_accounts"}),
}
# The account_info classifier has no separate knowledge document; the reviewed
# FAQ answer about statements is the allowed source for these requests (#16).
ACCOUNT_INFO_CHUNKS = frozenset({"faq-v1.0-5-3"})
ACCOUNT_INFO_PRODUCTS = frozenset({"dbo_tech"})


def _filters(
    state: AgentState, version: str, *, explicit_products: bool = False
) -> tuple[frozenset[str] | None, frozenset[str] | None]:
    assert state.classification is not None
    if state.classification.complexity is Complexity.COMPLEX or requires_l2(state):
        # L2 ищет регламент по всему корпусу эмбеддером, без привязки к категории:
        # классификатор может ошибаться или тема может быть составной.
        return None, None
    category = state.classification.category
    if category == "account_info":
        return ACCOUNT_INFO_PRODUCTS, ACCOUNT_INFO_CHUNKS
    if not explicit_products:
        return PRODUCT_GROUPS.get(category, frozenset({category})), None
    # Explicit product names disambiguate generic classifier categories.
    # Do not widen a specific product to a loan.
    question = (state.resolved_question or state.text_model).casefold()
    if state.resolved_question is not None:
        # A short reply resolves the operation, but not the card type. Do not
        # silently substitute debit, credit or SBP-specific limits.
        return frozenset({"cards"}), None
    explicit = {
        product
        for product, pattern in (
            ("credit_cards", r"\bкредитк\w*\b|\bкредитн\w*\s+карт\w*\b"),
            ("debit_cards", r"\bдебетов\w*\s+карт\w*\b|\bдебетник\w*\b"),
            ("savings_accounts", r"\bнакопительн\w*\s+сч[её]т\w*\b"),
        )
        if re.search(pattern, question)
    }
    if len(explicit) == 1:
        product = next(iter(explicit))
        return frozenset(
            {product, "cards"} if product in {"credit_cards", "debit_cards"} else {product}
        ), None
    return PRODUCT_GROUPS.get(category, frozenset({category})), None


class RetrievalNode:
    name = "retrieval"
    requires = frozenset({"classification", "text_model"})
    writes = frozenset(
        {
            "retrieved_chunks",
            "intents",
            "grounding",
            "clarification",
            "evidence_excerpt",
            "answer",
            "reply_verified",
            "cache_hit",
            "cache_layer",
        }
    )
    allowed_tools = frozenset({"search_knowledge_base"})
    is_stub = False

    def __init__(
        self,
        tools: ToolBox,
        version: str,
        reranker: Reranker | None = None,
        answerability: Answerability | None = None,
        faq_cache: FAQCache | None = None,
        *,
        multi_source: bool = False,
        corpus: list[Chunk] | None = None,
        model_revision: str = "",
    ) -> None:
        self.tools = tools
        self.reranker = reranker
        self.answerability = answerability
        self.corpus = {c.chunk_id: c for c in corpus} if isinstance(corpus, list) else {}
        # Cache lifetime is one immutable graph/index. The card digest binds product,
        # slots and corpus bytes. Also separate model revisions and thresholds.
        namespace = f"{model_revision}:{getattr(reranker, 'revision', '')}:{getattr(answerability, 'threshold', None)}"
        self.faq_cache = faq_cache or FAQCache(namespace=namespace)
        self.multi_source = multi_source
        self.version = version.strip()
        if not self.version:
            raise ValueError("Укажите версию документов для поиска")

    def _check_grounding(self, state: AgentState) -> bool:
        return (
            self.answerability is not None
            and state.classification is not None
            and state.classification.complexity is Complexity.SIMPLE
            and not requires_l2(state)
        )

    def __call__(self, state: AgentState) -> AgentState:
        check_grounding = self._check_grounding(state)
        query = redact_residual_numbers(state.resolved_question or state.text_model)
        if check_grounding and is_card_limit_question(query):
            return state.model_copy(
                update={
                    "grounding": "clarify",
                    "clarification": "Уточните, пожалуйста, о каком лимите речь: на снятие наличных, покупки или переводы?",
                }
            )

        products, chunks = _filters(
            state, self.version, explicit_products=self.answerability is not None
        )
        assert state.classification is not None
        card = (
            match_card(query, state.classification)
            if (
                check_grounding
                and classifier_allows_auto(state)
                and normalize_question(query) == normalize_question(state.text_raw)
            )
            else None
        )
        if (
            not card
            and check_grounding
            and self.answerability
            and self.reranker
            and classifier_allows_auto(state)
            and evaluate_rules(state) is None
            and (task := applicable_task(state))
        ):
            return prove(
                state,
                task,
                self.tools,
                self.version,
                self.corpus,
                self.reranker,
                self.answerability,
            )
        # Equivalent wording must pass fresh ranking and the head, even on a warm cache.
        if check_grounding and classifier_allows_auto(state):
            assert products is not None
            cached = self.faq_cache.lookup_exact(
                query,
                category=state.classification.category,
                products=products,
                version=self.version,
                chunk_ids=chunks,
            )
            if (
                card
                and exact_question(query)
                and card.product in products
                and card.version == self.version
                and (chunks is None or card.source_chunk_id in chunks)
            ):
                source = self.corpus.get(card.source_chunk_id)
                if not self.corpus and cached:
                    source = cached.chunk
                if source and card.supports(query, source):
                    exact = bool(cached and cached.chunk == source)
                    answer = cached.answer if cached and exact else build_faq_answer(source)
                    if (
                        answer
                        and check_verified_answer(
                            answer,
                            source,
                            state.classification,
                            sensitive_values=tuple(state.mask_map.values()),
                        ).allowed
                    ):
                        if not exact:
                            self.faq_cache.store(
                                query,
                                category=state.classification.category,
                                chunk=source,
                                answer=answer,
                                classification=state.classification,
                            )
                        hit = SearchResult(
                            chunk=source,
                            score=1,
                            bm25_score=0,
                            dense_score=0,
                            constraints_satisfied=True,
                        )
                        return state.model_copy(
                            update={
                                "grounding": "supported",
                                "retrieved_chunks": [hit],
                                "evidence_excerpt": source.text,
                                "answer": answer,
                                "reply_verified": True,
                                "cache_hit": exact,
                                "cache_layer": "exact" if exact else None,
                            }
                        )
        result = cast(
            SearchResponse,
            self.tools.invoke(
                "search_knowledge_base",
                {
                    "text": query,
                    "products": products,
                    "chunk_ids": chunks,
                    "version": self.version,
                },
            ),
        )
        hits = [
            hit
            for hit in result.hits
            if (products is None or hit.chunk.product in products)
            and hit.chunk.version == self.version
            and (chunks is None or hit.chunk.chunk_id in chunks)
        ]
        if check_grounding and classifier_allows_auto(state):
            assert products is not None
            cached = self.faq_cache.lookup_semantic(
                result.query_vector,
                encoder_identity=result.encoder_identity,
                query=query,
                category=state.classification.category,
                products=products,
                version=self.version,
                chunk_ids=chunks,
            )
            if cached is not None and any(hit.chunk == cached.chunk for hit in hits):
                # Candidate only. Do not reorder the calibrated input or skip any check.
                state = state.model_copy(update={"cache_hit": True, "cache_layer": "semantic"})
        # L2 keeps the curated GPB-55 document order. Other L2 requests may
        # benefit from reranking, but model failure must not block their handoff.
        if (
            hits
            and self.reranker is not None
            and (check_grounding or (chunks is None and len(hits) > 1))
        ):
            try:
                scores = self.reranker.score(query, [hit.chunk.text for hit in hits])
                if len(scores) != len(hits) or not all(isfinite(score) for score in scores):
                    raise ValueError("Некорректные оценки реранкера")
                hits = [
                    hits[index].model_copy(update={"reranker_score": scores[index]})
                    for index in sorted(range(len(hits)), key=scores.__getitem__, reverse=True)
                ]
            except Exception as error:
                if check_grounding:
                    raise
                logging.getLogger(__name__).warning(
                    "L2 search retained its original ranking after %s", type(error).__name__
                )
        if not check_grounding:
            return state.model_copy(update={"retrieved_chunks": hits})

        # The trained classifier predicts whether the first reranked candidate
        # contains sufficient information; it was calibrated on this exact order.
        if hits and self.answerability is not None:
            candidate = hits[0]
            if candidate.reranker_score is None:
                raise ValueError("Источник не получил оценку реранкера")
            score = self.answerability.score(
                query, candidate.reranker_score, result.query_vector, result.encoder_identity
            )
            if not isfinite(score) or not 0 <= score <= 1:
                raise ValueError("Некорректная вероятность опоры")
            constraints_satisfied = covers_quantitative_constraints(query, candidate.chunk)
            candidate = candidate.model_copy(
                update={
                    "answerability_score": score,
                    "constraints_satisfied": constraints_satisfied,
                }
            )
            hits[0] = candidate
            if score >= self.answerability.threshold and constraints_satisfied:
                answer = (
                    build_faq_answer(candidate.chunk)
                    if (
                        card
                        and card.supports(query, candidate.chunk)
                        and (
                            not self.corpus
                            or self.corpus.get(card.source_chunk_id) == candidate.chunk
                        )
                    )
                    else None
                )
                if answer is not None:
                    assert state.classification is not None
                    verdict = check_verified_answer(
                        answer,
                        candidate.chunk,
                        state.classification,
                        sensitive_values=tuple(state.mask_map.values()),
                    )
                    if not verdict.allowed:
                        return state.model_copy(
                            update={
                                "grounding": "unsupported",
                                "retrieved_chunks": hits,
                                "answer": None,
                                "reply_verified": False,
                                "cache_hit": False,
                                "cache_layer": None,
                            }
                        )
                    self.faq_cache.store(
                        query,
                        category=state.classification.category,
                        chunk=candidate.chunk,
                        answer=answer,
                        classification=state.classification,
                        vector=result.query_vector,
                        encoder_identity=result.encoder_identity,
                    )
                    return state.model_copy(
                        update={
                            "grounding": "supported",
                            "retrieved_chunks": [candidate],
                            "evidence_excerpt": candidate.chunk.text,
                            "answer": answer,
                            "reply_verified": True,
                            "cache_hit": False,
                            "cache_layer": None,
                        }
                    )
                return state.model_copy(
                    update={
                        "grounding": "supported",
                        # Only the first source was scored by the calibrated head.
                        "retrieved_chunks": [candidate],
                        "evidence_excerpt": candidate.chunk.text,
                        "answer": None,
                        "reply_verified": False,
                    }
                )
        return state.model_copy(
            update={
                "grounding": "unsupported",
                "retrieved_chunks": hits,
                "answer": None,
                "reply_verified": False,
            }
        )

    def describe(self, state: AgentState) -> dict[str, JsonValue]:
        products, chunks = _filters(
            state, self.version, explicit_products=self.answerability is not None
        )
        task = applicable_task(state)
        if task and not match_card(state.text_raw, state.classification):
            products = None
            chunks = None
        return {
            "procedure": task.topic
            if task and not match_card(state.text_raw, state.classification)
            else None,
            "products": cast(
                JsonValue,
                (
                    [*sorted(products)]
                    if products is not None
                    else sorted({hit.chunk.product for hit in state.retrieved_chunks})
                ),
            ),
            "chunk_ids": [*sorted(chunks)] if chunks is not None else None,
            "version": self.version,
            # Reaching this node already implies no early routing veto.
            "eligible_before_retrieval": self._check_grounding(state)
            and classifier_allows_auto(state),
            "direct_card": bool(
                state.answer
                and state.retrieved_chunks
                and state.retrieved_chunks[0].answerability_score is None
            ),
            "grounding": state.grounding,
            "answer_generated": state.answer is not None,
            "reply_verified": state.reply_verified,
            "cache_hit": state.cache_hit,
            "cache_layer": state.cache_layer,
            "cache_stats": cast(JsonValue, self.faq_cache.stats()),
            "answerability_threshold": self.answerability.threshold
            if self.answerability is not None
            else None,
            "sources": [
                {
                    "chunk_id": hit.chunk.chunk_id,
                    "section": hit.chunk.section,
                    "source_url": str(hit.chunk.source_url),
                    "product": hit.chunk.product,
                    "version": hit.chunk.version,
                    "date": hit.chunk.date.isoformat(),
                    "score": hit.score,
                    "bm25_score": hit.bm25_score,
                    "dense_score": hit.dense_score,
                    "reranker_score": hit.reranker_score,
                    "answerability_score": hit.answerability_score,
                    "constraints_satisfied": hit.constraints_satisfied,
                }
                for hit in state.retrieved_chunks
            ],
        }
