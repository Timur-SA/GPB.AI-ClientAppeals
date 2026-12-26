"""Two-level FAQ cache: exact normalized match plus semantic BGE vector match."""

from __future__ import annotations

import os
from dataclasses import dataclass
from math import sqrt
from threading import Lock

from pipeline.answers import VerifiedAnswer, check_verified_answer
from pipeline.DataModels import Classification
from pipeline.retrieval.chunks import Chunk
from pipeline.retrieval.constraints import covers_quantitative_constraints
from pipeline.retrieval.verified_faq import (
    RULE_REVISION,
    exact_question,
    match_card,
    normalize_question,
)

DEFAULT_SIMILARITY_THRESHOLD = float(os.environ.get("AGENT_FAQ_CACHE_THRESHOLD", "0.95"))
DEFAULT_MAX_ENTRIES = 1024


@dataclass(frozen=True)
class FAQCacheEntry:
    chunk: Chunk
    answer: VerifiedAnswer
    category: str
    question: str
    vector: tuple[float, ...] | None = None
    encoder_identity: str | None = None
    classification: Classification | None = None


class FAQCache:
    """Only verified FAQ answers enter and leave the cache."""

    def __init__(
        self,
        *,
        namespace: str = "local",
        similarity_threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
        max_entries: int = DEFAULT_MAX_ENTRIES,
    ) -> None:
        self.namespace = (namespace, RULE_REVISION)
        self.similarity_threshold = similarity_threshold
        self.max_entries = max_entries
        self._exact: dict[tuple[object, ...], FAQCacheEntry] = {}
        self._semantic: dict[tuple[str, str], list[FAQCacheEntry]] = {}
        self._lock = Lock()
        self.exact_lookups = 0
        self.semantic_lookups = 0
        self.exact_hits = 0
        self.semantic_hits = 0

    @property
    def entries(self) -> int:
        with self._lock:
            return len(self._exact)

    def stats(self) -> dict[str, float | int]:
        with self._lock:
            lookups = self.exact_lookups
            hits = self.exact_hits + self.semantic_hits
            return {
                "lookups": lookups,
                "exact_lookups": self.exact_lookups,
                "semantic_lookups": self.semantic_lookups,
                "exact_hits": self.exact_hits,
                "semantic_hits": self.semantic_hits,
                "misses": lookups - hits,
                "hit_rate": hits / lookups if lookups else 0.0,
                "entries": len(self._exact),
                "similarity_threshold": self.similarity_threshold,
            }

    @staticmethod
    def _acceptable(
        entry: FAQCacheEntry,
        *,
        products: frozenset[str],
        version: str,
        chunk_ids: frozenset[str] | None,
        query: str,
    ) -> bool:
        chunk = entry.chunk
        if chunk.product not in products or chunk.version != version:
            return False
        if chunk_ids is not None and chunk.chunk_id not in chunk_ids:
            return False
        if not covers_quantitative_constraints(query, chunk):
            return False
        card = match_card(entry.question, entry.classification)
        return bool(
            card
            and card.supports(entry.question, chunk)
            and check_verified_answer(entry.answer, chunk, entry.classification).allowed
        )

    def lookup_exact(
        self,
        query: str,
        *,
        category: str,
        products: frozenset[str],
        version: str,
        chunk_ids: frozenset[str] | None = None,
    ) -> FAQCacheEntry | None:
        normalized = normalize_question(query)
        with self._lock:
            self.exact_lookups += 1
            if not exact_question(query):
                return None
            entry = next(
                (
                    self._exact[k]
                    for product in products
                    if (k := (self.namespace, category, product, normalized, version))
                    in self._exact
                ),
                None,
            )
            if entry is not None and self._acceptable(
                entry,
                products=products,
                version=version,
                chunk_ids=chunk_ids,
                query=query,
            ):
                self.exact_hits += 1
                return entry
        return None

    def lookup_semantic(
        self,
        vector: list[float] | tuple[float, ...] | None,
        *,
        encoder_identity: str | None,
        query: str,
        category: str,
        products: frozenset[str],
        version: str,
        chunk_ids: frozenset[str] | None = None,
    ) -> FAQCacheEntry | None:
        with self._lock:
            self.semantic_lookups += 1
            if vector is None or encoder_identity is None:
                return None
            query_values = [float(value) for value in vector]
            norm = sqrt(sum(value * value for value in query_values))
            if norm == 0:
                return None
            query_vector = [value / norm for value in query_values]
            best_score = -1.0
            best_entry: FAQCacheEntry | None = None
            for entry in self._semantic.get((category, version), []):
                if entry.vector is None or entry.encoder_identity != encoder_identity:
                    continue
                if not self._acceptable(
                    entry,
                    products=products,
                    version=version,
                    chunk_ids=chunk_ids,
                    query=query,
                ):
                    continue
                stored_values = [float(value) for value in entry.vector]
                if len(stored_values) != len(query_vector):
                    continue
                stored_norm = sqrt(sum(value * value for value in stored_values))
                if stored_norm == 0:
                    continue
                score = sum(
                    query_value * (stored_value / stored_norm)
                    for query_value, stored_value in zip(query_vector, stored_values, strict=True)
                )
                if score >= self.similarity_threshold and score > best_score:
                    best_score = score
                    best_entry = entry
            if best_entry is not None:
                self.semantic_hits += 1
            return best_entry

    def store(
        self,
        query: str,
        *,
        category: str,
        chunk: Chunk,
        answer: VerifiedAnswer,
        classification: Classification,
        vector: list[float] | tuple[float, ...] | None = None,
        encoder_identity: str | None = None,
    ) -> None:
        normalized = normalize_question(query)
        card = match_card(query, classification)
        if (
            card is None
            or card.category != category
            or not card.supports(query, chunk)
            or not check_verified_answer(answer, chunk, classification).allowed
        ):
            return
        entry = FAQCacheEntry(
            chunk=chunk,
            answer=answer,
            category=category,
            question=normalized,
            vector=tuple(float(value) for value in vector) if vector is not None else None,
            encoder_identity=encoder_identity,
            classification=classification,
        )
        key = (self.namespace, category, chunk.product, normalized, chunk.version)
        with self._lock:
            if key not in self._exact and len(self._exact) >= self.max_entries:
                return
            self._exact[key] = entry
            if entry.vector is not None and entry.encoder_identity is not None:
                bucket = self._semantic.setdefault((category, chunk.version), [])
                bucket = [
                    item
                    for item in bucket
                    if not (item.question == normalized and item.chunk.chunk_id == chunk.chunk_id)
                ]
                bucket.append(entry)
                self._semantic[(category, chunk.version)] = bucket[-self.max_entries :]
