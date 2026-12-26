"""Evaluate public facts in an isolated temporary index without a delivery path."""

import hashlib
import json
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit

from pipeline.retrieval.answerability import create_answerability
from pipeline.retrieval.chunks import Chunk
from pipeline.retrieval.dense import User2Encoder
from pipeline.retrieval.index import HybridSearch, build_index, read_index_metadata
from pipeline.retrieval.reranker import EnglishRussianMiniLMReranker

PUBLIC = Path(__file__).resolve().parents[1] / "docs" / "faq-public-candidates.json"
PROBES = {
    "mobile_network": "Как проверить интернет для мобильного банка при проблемах со входом?",
    "android_cache": "Что очистить на Android, если не удается войти в мобильный банк?",
    "ios_restart": "Как поступить на iOS, если не открывается вход в банк?",
    "browser_login": "Что попробовать при сбое входа через веб-браузер?",
    "card_statement": "Покажет ли выписка по карте остатки в начале и конце периода?",
    "card_activity": "Где найти чек по конкретной операции карты?",
    "credit_schedule": "Как открыть график ипотечных платежей?",
    "deposit_terms": "Где ознакомиться с полным текстом условий вклада?",
    "statement_order": "Как заказать справку через раздел помощи с доставкой на почту?",
}


def candidate_chunks() -> list[Chunk]:
    data = json.loads(PUBLIC.read_text(encoding="utf-8"))
    if data["status"] != "candidate_only" or data["snapshot"] != "web-2026-12-26.1":
        raise ValueError("Unexpected candidate status or snapshot")
    chunks = []
    for item in data["claims"]:
        url = data["sources"][item["source"]]
        if (
            urlsplit(url).netloc != "www.gazprombank.ru"
            or not url.startswith("https://")
            or not item["excludes"]
        ):
            raise ValueError("Unscoped public fact")
        chunks.append(
            Chunk(
                chunk_id=item["key"],
                version=data["snapshot"],
                product=item["product"],
                section=item["section"],
                source_url=url,
                date=date.fromisoformat(data["checked"]),
                text=item["fact"],
            )
        )
    if len(chunks) != len(PROBES) or {c.chunk_id for c in chunks} != set(PROBES):
        raise ValueError("Missing or conflicting claims")
    return chunks


def evaluate() -> dict:
    chunks = candidate_chunks()
    results = []
    with TemporaryDirectory() as tmp:
        src = Path(tmp) / "candidates.jsonl"
        index = Path(tmp) / "candidates.npz"
        src.write_text("".join(c.model_dump_json() + "\n" for c in chunks), encoding="utf-8")
        enc = User2Encoder()
        build_index(src, index, enc)
        search = HybridSearch(src, index, enc)
        rank = EnglishRussianMiniLMReranker()
        head = create_answerability(enc)
        for key, query in PROBES.items():
            hits, vector = search.search_with_vector(query)
            scores = rank.score(query, [hit.chunk.text for hit in hits])
            best = max(range(len(scores)), key=scores.__getitem__)
            if vector is None:
                raise ValueError("Missing local query vector")
            score = head.score(query, scores[best], vector.tolist(), enc.identity)
            results.append(
                dict(
                    probe=key,
                    top=hits[best].chunk.chunk_id,
                    score=score,
                    above_threshold=score >= head.threshold,
                )
            )
        return dict(
            status="candidate_only",
            source_sha256=hashlib.sha256(PUBLIC.read_bytes()).hexdigest(),
            metadata=read_index_metadata(index),
            threshold=head.threshold,
            results=results,
        )


if __name__ == "__main__":
    print(json.dumps(evaluate(), indent=2))
