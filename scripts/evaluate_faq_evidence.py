"""Offline research only. No production registration, client or delivery adapter."""

import hashlib
import json
import re
from collections.abc import Iterable
from datetime import date
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory

from pipeline.agent_intake.tools import PrepareTextArguments, prepare_text
from pipeline.l2.entities import redact_residual_numbers
from pipeline.retrieval.answerability import create_answerability
from pipeline.retrieval.chunks import Chunk
from pipeline.retrieval.dense import User2Encoder
from pipeline.retrieval.index import HybridSearch, build_index, read_index_metadata
from pipeline.retrieval.reranker import EnglishRussianMiniLMReranker

FACTS = Path(__file__).resolve().parents[1] / "docs" / "faq-v3-candidates.json"
DIGEST = "b33573cc94142fa2f9ee25f262e84473420a1c782eaae8be8762bc9c17eaa102"
CARD = frozenset({"web_card", "available_dates", "email_pdf"})
PROBES = (
    "Как заказать выписку по карте за выбранный период в PDF?",
    "Где в интернет-банке получить выписку по карте в PDF?",
    "Как оформить выписку по карте в формате PDF?",
    "Как заказать выписку по карте за выбранный период в PDF? С печатью!",
    "Как выгрузить историю всех платежей за календарный год?",
    "Принимают ли в консульстве заверенную выписку?",
    "Закажите мне выписку и пришлите в чат",
    "Какие суточные и месячные ограничения СБП для физлиц?",
    "Покажите ставки по месяцам по вкладу",
    "Как мне повысить лимит платежа в бизнес-банке?",
    "Есть ли телефонная поддержка для мобильного банка предпринимателей?",
    "Кто подписывает распоряжение в бизнес-банке?",
)
# Deliberately narrower than a request for a complete archive. This
# describes a research proposal for a web procedure, never a live match.
ORDER = re.compile(
    r"(?:как|где)(?: в интернет-банке)? (?:заказать|получить|оформить) "
    r"выписку по карте(?: за (?:выбранный|доступный|произвольный) период)? "
    r"в (?:формате )?pdf[?.]?",
    re.IGNORECASE,
)


def sources(path: Path = FACTS) -> tuple[list[Chunk], dict[str, frozenset[str]]]:
    content = path.read_text(encoding="utf8")
    if hashlib.sha256(content.encode()).hexdigest() != DIGEST:
        raise ValueError("Review the changed public source snapshot first")
    data = json.loads(content)
    chunks = []
    covers = {}
    for fact in data["claims"]:
        key = fact["id"]
        covers[key] = frozenset(fact["supports"])
        if not fact["excludes"] or covers[key].intersection(fact["excludes"]):
            raise ValueError("Missing claim boundaries")
        chunks.append(
            Chunk(
                chunk_id=key,
                product=fact["product"],
                section=fact["locator"],
                version=fact.get("source_version", data["snapshot"]),
                date=date.fromisoformat(fact.get("source_version", data["checked"])),
                source_url=fact["url"],
                text=fact["text"],
            )
        )
    return chunks, covers


def proposed(text: str, *, product: str, top: str, facts: frozenset[str], strong: bool) -> bool:
    """Only a generic request for an available statement can fit this evidence."""
    return (
        product == "retail_web_card"
        and strong
        and top == "card_pdf"
        and facts >= CARD
        and ORDER.fullmatch(text) is not None
    )


def evaluate(requests: Iterable[tuple[str, str]]) -> dict:
    chunks, coverage = sources()
    results = []
    with TemporaryDirectory() as tmp:
        src = Path(tmp) / "public.jsonl"
        idx = Path(tmp) / "public.npz"
        src.write_text("".join(c.model_dump_json() + "\n" for c in chunks), encoding="utf8")
        encoder = User2Encoder()
        build_index(src, idx, encoder)
        search = HybridSearch(src, idx, encoder)
        rank = EnglishRussianMiniLMReranker()
        head = create_answerability(encoder)
        for text, product in requests:
            prepared = prepare_text(PrepareTextArguments(text=text))
            query = redact_residual_numbers(str(prepared["text_model"]))
            hits, vector = search.search_with_vector(query)
            scores = rank.score(query, [h.chunk.text for h in hits])
            if (
                vector is None
                or not scores
                or len(scores) != len(hits)
                or not all(isfinite(v) for v in scores)
            ):
                raise ValueError("Incomplete research search")
            best = max(range(len(scores)), key=scores.__getitem__)
            top = hits[best].chunk.chunk_id
            score = head.score(query, scores[best], vector.tolist(), encoder.identity)
            strong = head.threshold <= score <= 1 and scores.count(scores[best]) == 1
            candidate = (
                not prepared["mask_map"]
                and not prepared["has_sensitive_data"]
                and query == text
                and proposed(text, product=product, top=top, facts=coverage[top], strong=strong)
            )
            results.append(
                dict(
                    top=top,
                    score=score,
                    above_threshold=strong,
                    masked=query != text,
                    proposal=candidate,
                )
            )
        return dict(
            status="research_only",
            snapshot_sha256=DIGEST,
            index=read_index_metadata(idx),
            threshold=head.threshold,
            results=results,
        )


if __name__ == "__main__":
    print(json.dumps(evaluate((q, "retail_web_card") for q in PROBES), indent=2))
