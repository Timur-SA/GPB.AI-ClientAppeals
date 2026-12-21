"""Measure GPB-53 and a cross-encoder on the same candidate pools."""

import argparse
import csv
import json
import sys
from dataclasses import dataclass
from functools import partial
from math import isfinite
from pathlib import Path
from statistics import median

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline.orchestrator.nodes.retrieval import PRODUCT_GROUPS
from pipeline.retrieval.chunks import DEFAULT_SOURCE
from pipeline.retrieval.config import INDEX_PATHS, create_encoder
from pipeline.retrieval.index import HybridSearch
from pipeline.retrieval.reranker import BGEReranker, EnglishRussianMiniLMReranker
from scripts.evaluate_retrieval import measured

CASES = Path("data/rag/gpb58/cases.tsv")
DEPTHS = (3, 6)
SPLITS = ("calibration", "holdout", "challenge")


class MiniLMReranker(BGEReranker):
    model_id = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
    revision = "1427fd652930e4ba29e8149678df786c240d8825"


class RussianMSMarcoReranker(BGEReranker):
    model_id = "DiTy/cross-encoder-russian-msmarco"
    revision = "9029bab08103ad171724b510d312befa5b476293"


RERANKERS = {
    "bge": BGEReranker,
    "minilm": MiniLMReranker,
    "minilm-en-ru": EnglishRussianMiniLMReranker,
    "russian-msmarco": RussianMSMarcoReranker,
}


@dataclass(frozen=True)
class Case:
    id: str
    split: str
    product: str
    version: str
    expected: frozenset[str]
    question: str

    @property
    def products(self) -> frozenset[str]:
        return PRODUCT_GROUPS.get(self.product, frozenset({self.product}))


def read_cases(engine: HybridSearch, path: Path = CASES) -> list[Case]:
    chunks = {chunk.chunk_id: chunk for chunk in engine.chunks}
    cases: list[Case] = []
    with path.open(encoding="utf-8", newline="") as source:
        for row in csv.DictReader(source, delimiter="\t"):
            labels = row.pop("expected")
            expected = frozenset() if labels == "-" else frozenset(labels.split())
            case = Case(expected=expected, **row)
            if not case.question.strip() or case.split not in SPLITS:
                raise ValueError(f"{case.id}: invalid question or split")
            if not labels or any(
                label not in chunks
                or chunks[label].product not in case.products
                or chunks[label].version != case.version
                for label in expected
            ):
                raise ValueError(f"{case.id}: invalid expected chunk")
            cases.append(case)
    if len({case.id for case in cases}) != len(cases) or len(
        {" ".join(case.question.casefold().split()) for case in cases}
    ) != len(cases):
        raise ValueError("Duplicate case ID or question")
    return cases


def run_case(engine: HybridSearch, model: BGEReranker, case: Case) -> dict:
    hits, search_ms = measured(
        lambda: engine.search(
            case.question, product=case.products, version=case.version, top_k=max(DEPTHS)
        )
    )
    if any(
        hit.chunk.product not in case.products or hit.chunk.version != case.version for hit in hits
    ):
        raise ValueError(f"{case.id}: search returned a chunk outside the product/version filter")
    row = {
        "id": case.id,
        "model": model.model_id,
        "revision": model.revision,
        "split": case.split,
        "expected": sorted(case.expected),
        "baseline": [hit.chunk.chunk_id for hit in hits],
        "search_ms": search_ms,
    }
    for depth in DEPTHS:
        prefix = hits[:depth]
        passages = [hit.chunk.text for hit in prefix]
        scores, elapsed = (
            measured(partial(model.score, case.question, passages)) if passages else ([], 0.0)
        )
        if len(scores) != len(prefix) or not all(isfinite(score) for score in scores):
            raise ValueError(f"{case.id}: invalid reranker scores")
        ranked = sorted(
            zip(scores, (hit.chunk.chunk_id for hit in prefix), strict=True),
            key=lambda pair: pair[0],
            reverse=True,
        )
        row[f"rerank_{depth}"] = [{"id": chunk_id, "score": score} for score, chunk_id in ranked]
        row[f"rerank_{depth}_ms"] = elapsed
    return row


def summarize(rows: list[dict]) -> None:
    for split in dict.fromkeys(row["split"] for row in rows):
        selected = [row for row in rows if row["split"] == split]
        positives = [row for row in selected if row["expected"]]
        for name in ("baseline", *(f"rerank_{depth}" for depth in DEPTHS)):
            rankings = [
                (
                    row[name] if name == "baseline" else [hit["id"] for hit in row[name]],
                    row["expected"],
                )
                for row in positives
            ]
            hit1 = sum(bool(set(ids[:1]).intersection(expected)) for ids, expected in rankings)
            hit3 = sum(bool(set(ids[:3]).intersection(expected)) for ids, expected in rankings)
            pool = sum(bool(set(ids).intersection(expected)) for ids, expected in rankings)
            timings = [
                row["search_ms"] + (0 if name == "baseline" else row[f"{name}_ms"])
                for row in selected
                if row["baseline"]
            ]
            print(
                f"{split} {name:10} H@1={hit1}/{len(positives)} H@3={hit3}/{len(positives)} pool={pool}/{len(positives)} median={median(timings):.0f} ms"
            )


def summarize_score_overlap(rows: list[dict]) -> None:
    for split in dict.fromkeys(row["split"] for row in rows):
        selected = [row for row in rows if row["split"] == split]
        for depth in DEPTHS:
            good: list[tuple[float, str]] = []
            bad: list[tuple[float, str]] = []
            for row in selected:
                ranking = row[f"rerank_{depth}"]
                if not ranking:
                    continue
                top = ranking[0]
                sample = (top["score"], row["id"])
                (good if top["id"] in row["expected"] else bad).append(sample)
            if good and bad:
                lowest, good_id = min(good)
                highest, bad_id = max(bad)
                print(
                    f"{split} rerank_{depth} score overlap: "
                    f"min correct={lowest:.3f} ({good_id}), max wrong={highest:.3f} ({bad_id})"
                )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--index", type=Path, default=INDEX_PATHS["bge"])
    parser.add_argument("--cases", type=Path, default=CASES)
    parser.add_argument("--reranker", choices=RERANKERS, default="bge")
    parser.add_argument("--split", choices=SPLITS, action="append")
    args = parser.parse_args()
    engine = HybridSearch(DEFAULT_SOURCE, args.index, create_encoder("bge"))
    model = RERANKERS[args.reranker]()
    cases = [
        case
        for case in read_cases(engine, args.cases)
        if not args.split or case.split in args.split
    ]
    if not cases:
        parser.error("В выбранных наборах нет вопросов")
    run_case(engine, model, cases[0])  # Warm up both models before taking measurements.
    rows = [run_case(engine, model, case) for case in cases]
    summarize(rows)
    summarize_score_overlap(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


if __name__ == "__main__":
    main()
