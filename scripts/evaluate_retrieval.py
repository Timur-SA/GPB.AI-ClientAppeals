"""Сравнить ранжирование и измерить стоимость этапов поиска GPB-53."""

import argparse
import csv
import platform
import sys
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from math import log2
from pathlib import Path
from statistics import mean, median
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline.retrieval.bge import BGEEncoder
from pipeline.retrieval.bm25 import BM25
from pipeline.retrieval.chunks import DEFAULT_SOURCE
from pipeline.retrieval.dense import E5Encoder
from pipeline.retrieval.index import HybridSearch, build_index, normalize_scores
from scripts.retrieval_models import BGEReranker, QwenEncoder, User2SmallEncoder, UserBGEEncoder

SPLITS = ("questions.tsv", "check.tsv", "holdout.tsv", "confirmation.tsv", "api_check.tsv")


class E5Base(E5Encoder):
    model_id = "intfloat/multilingual-e5-base"
    revision = "d128750597153bb5987e10b1c3493a34e5a4502a"
    identity = f"{model_id}@{revision}"
    dimension = 768


@dataclass(frozen=True)
class Question:
    text: str
    expected: frozenset[str]
    group: str = ""


def read_questions(path: Path, known_ids: set[str]) -> list[Question]:
    questions = []
    seen: set[str] = set()
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        fields = line.split("\t")
        if len(fields) not in (2, 3):
            raise ValueError(f"{path}:{line_number}: ожидались вопрос и метки, возможно с темой")
        *group, query, labels = (field.strip() for field in fields)
        expected = frozenset(labels.split())
        if not query.strip() or not expected or expected - known_ids:
            raise ValueError(f"{path}:{line_number}: проверьте разметку вопроса {query!r}")
        key = query.casefold()
        if key in seen:
            raise ValueError(f"{path}:{line_number}: повтор вопроса {query!r}")
        seen.add(key)
        questions.append(Question(query, expected, group[0] if group else ""))
    if not questions:
        raise ValueError(f"{path}: список вопросов пуст")
    return questions


def rank(scores: dict[int, float]) -> list[int]:
    return sorted(scores, key=scores.__getitem__, reverse=True)


def reference_rrf(
    dense: list[int], lexical: list[int], *, constant: int = 60, dense_weight: int = 1
) -> list[int]:
    scores: dict[int, float] = {}
    for ranking, weight in ((dense, dense_weight), (lexical, 1)):
        for position, i in enumerate(ranking, start=1):
            scores[i] = scores.get(i, 0.0) + weight / (constant + position)
    return rank(scores)


def quality(ranking: list[str], expected: frozenset[str]) -> dict[str, float]:
    positions = [pos for pos, item in enumerate(ranking[:10], start=1) if item in expected]
    first = positions[0] if positions else None
    dcg = sum(1 / log2(pos + 1) for pos in positions)
    ideal = sum(1 / log2(pos + 1) for pos in range(1, min(10, len(expected)) + 1))
    return {
        "Hit@1": float(first == 1),
        "Hit@3": float(first is not None and first <= 3),
        "Hit@10": float(bool(positions)),
        "MRR@10": 1 / first if first else 0.0,
        "nDCG@10": dcg / ideal,
    }


def measured[T](operation: Callable[[], T]) -> tuple[T, float]:
    start = perf_counter()
    result = operation()
    return result, (perf_counter() - start) * 1000


def evaluate(
    engine: HybridSearch,
    questions: list[Question],
    split: str,
    repeats: int,
    reranker: BGEReranker | None = None,
    *,
    known_product: bool = False,
) -> list[dict]:
    ids = [chunk.chunk_id for chunk in engine.chunks]
    products_by_id = {chunk.chunk_id: chunk.product for chunk in engine.chunks}
    families: dict[str, frozenset[str]] = {}
    if known_product:
        from pipeline.orchestrator.nodes.retrieval import PRODUCT_GROUPS

        families = {product: family for family in PRODUCT_GROUPS.values() for product in family}
    title_index = BM25([chunk.section for chunk in engine.chunks])
    timings: dict[str, list[float]] = {
        label: [] for label in ("BM25 scores", "query embedding", "dot product", "HybridSearch")
    }
    rows: list[dict] = []
    rerank_timings = []
    for question in questions:
        query = question.text
        products = None
        version = None
        if known_product:
            labels = {products_by_id[chunk_id] for chunk_id in question.expected}
            products = frozenset(
                member for product in labels for member in families.get(product, {product})
            )
            version = "1.0"
        selected = [
            i
            for i, chunk in enumerate(engine.chunks)
            if (products is None or chunk.product in products)
            and (version is None or version == chunk.version)
        ]
        if not selected:
            raise ValueError(f"Нет кандидатов после фильтра для вопроса {query!r}")
        candidates = set(selected)
        vectors = engine.vectors[selected]
        for _ in range(repeats):
            lexical, bm25_ms = measured(partial(engine.lexical.scores, query, candidates))
            vector, query_ms = measured(partial(engine.encoder.query, query))
            similarities, dot_ms = measured(partial(np.matmul, vectors, vector))
            hits, search_ms = measured(
                partial(engine.search, query, top_k=10, product=products, version=version)
            )
            for samples, elapsed in zip(
                timings.values(), (bm25_ms, query_ms, dot_ms, search_ms), strict=True
            ):
                samples.append(elapsed)

        dense = dict(zip(selected, similarities.tolist(), strict=True))
        dense_order, lexical_order = rank(dense), rank(lexical)
        sparse_norm = normalize_scores({i: lexical.get(i, 0.0) for i in dense})
        dense_norm = normalize_scores(dense)
        linear = rank({i: 0.8 * dense_norm[i] + 0.2 * sparse_norm[i] for i in dense})
        title_scores = title_index.scores(query, candidates)
        title_norm = normalize_scores({i: title_scores.get(i, 0.0) for i in dense})
        titles = rank(
            {i: 0.8 * dense_norm[i] + 0.1 * sparse_norm[i] + 0.1 * title_norm[i] for i in dense}
        )
        rankings = {
            "BM25": [ids[i] for i in lexical_order],
            "Dense": [ids[i] for i in dense_order],
            "RRF-60": [ids[i] for i in reference_rrf(dense_order, lexical_order)],
            "RRF-5": [
                ids[i]
                for i in reference_rrf(dense_order, lexical_order, constant=5, dense_weight=2)
            ],
            "Linear 80/20": [ids[i] for i in linear],
            "Linear + trigrams": [hit.chunk.chunk_id for hit in hits],
            "Linear + titles": [ids[i] for i in titles],
        }
        if reranker is not None:
            baseline = hits[:10]
            scores, elapsed = measured(
                partial(reranker.score, query, [hit.chunk.text for hit in baseline])
            )
            rerank_timings.append(elapsed)
            order = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)
            rankings["Linear + trigrams + BGE reranker"] = [
                baseline[i].chunk.chunk_id for i in order
            ]
        for method, ranking in rankings.items():
            rows.append(
                {
                    "model": engine.encoder.identity,
                    "split": split,
                    "method": method,
                    "query": query,
                    "products": " ".join(sorted(products)) if products else "",
                    "group": question.group,
                    "expected": " ".join(sorted(question.expected)),
                    "top10": " ".join(ranking[:10]),
                    **quality(ranking, question.expected),
                }
            )

    print(f"\n{split} · {len(questions)} вопросов")
    for method in rankings:
        scores = [row for row in rows if row["method"] == method]
        hit_counts = "  ".join(
            f"{metric} {int(sum(row[metric] for row in scores))}/{len(scores)}"
            for metric in ("Hit@1", "Hit@3", "Hit@10")
        )
        averages = "  ".join(
            f"{metric} {mean(row[metric] for row in scores):.3f}"
            for metric in ("MRR@10", "nDCG@10")
        )
        print(f"{method:18s} {hit_counts}  {averages}")
    for label, samples in timings.items():
        print(
            f"{label:18s} p50 {median(samples):7.3f} мс  p95 {np.percentile(samples, 95):7.3f} мс"
        )
    if rerank_timings:
        print(
            f"BGE reranker       p50 {median(rerank_timings):.1f} мс  p95 {np.percentile(rerank_timings, 95):.1f} мс дополнительно"
        )
    return rows


def main() -> None:
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        choices=(
            "both",
            "all",
            "small",
            "base",
            "bge",
            "qwen",
            "user-bge",
            "user2-small",
            "deepvk",
        ),
        default="both",
    )
    parser.add_argument(
        "--rerank", action="store_true", help="С E5-small проверить повторное ранжирование BGE"
    )
    parser.add_argument("--csv", type=Path, help="Сохранить результаты по каждому вопросу")
    parser.add_argument(
        "--split", choices=SPLITS, action="append", help="Набор вопросов, можно повторить"
    )
    parser.add_argument(
        "--known-product", action="store_true", help="Искать по продукту из разметки и версии 1.0"
    )
    parser.add_argument("--threads", type=int, default=4, help="Число потоков PyTorch")
    parser.add_argument("--repeats", type=int, default=3, help="Замеров на вопрос")
    args = parser.parse_args()
    if args.repeats < 1 or args.threads < 1:
        parser.error("--threads и --repeats должны быть положительными")
    torch.set_num_threads(args.threads)
    print(f"{platform.platform()} · PyTorch {torch.__version__} · threads={args.threads}")
    rows: list[dict] = []
    models = {
        "both": (E5Encoder, E5Base),
        "all": (E5Encoder, E5Base, BGEEncoder, QwenEncoder),
        "small": (E5Encoder,),
        "base": (E5Base,),
        "bge": (BGEEncoder,),
        "qwen": (QwenEncoder,),
        "user-bge": (UserBGEEncoder,),
        "user2-small": (User2SmallEncoder,),
        "deepvk": (User2SmallEncoder, UserBGEEncoder),
    }
    if args.rerank and E5Encoder not in models[args.model]:
        parser.error("--rerank требует модель small")
    for model in models[args.model]:
        print(f"\n{model.identity} · {model.dimension} измерений")
        with TemporaryDirectory() as temp:
            path = Path(temp) / "index.npz"
            encoder, load_ms = measured(model)
            count, build_ms = measured(partial(build_index, DEFAULT_SOURCE, path, encoder))
            engine, open_ms = measured(partial(HybridSearch, DEFAULT_SOURCE, path, encoder))
            print(f"{count} чанков · {path.stat().st_size:,} байт")
            print(
                f"Загрузка модели {load_ms:.0f} мс · сборка {build_ms:.0f} мс · открытие {open_ms:.1f} мс"
            )
            for _ in range(5):
                engine.search("Как открыть вклад?")
            reranker = BGEReranker() if args.rerank and model is E5Encoder else None
            if reranker is not None:
                example_query = "Как открыть вклад?"
                example_hits = engine.search(example_query, top_k=10)
                reranker.score(example_query, [hit.chunk.text for hit in example_hits])
            known_ids = {chunk.chunk_id for chunk in engine.chunks}
            for name in args.split or SPLITS:
                questions = read_questions(DEFAULT_SOURCE.with_name(name), known_ids)
                rows.extend(
                    evaluate(
                        engine,
                        questions,
                        name,
                        args.repeats,
                        reranker,
                        known_product=args.known_product,
                    )
                )
            # Освобождаем веса перед загрузкой следующей модели.
            del engine, encoder, reranker

    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open("w", encoding="utf-8", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
