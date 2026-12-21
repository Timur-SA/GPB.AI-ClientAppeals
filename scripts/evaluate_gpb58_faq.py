"""Measure whether a question is close enough to an existing FAQ answer."""

import csv
import sys
from collections import Counter
from dataclasses import dataclass
from math import inf, nextafter
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline.orchestrator.nodes.retrieval import PRODUCT_GROUPS
from pipeline.retrieval.chunks import DEFAULT_SOURCE, load_chunks
from pipeline.retrieval.config import create_encoder
from scripts.evaluate_gpb58 import CASES

RAG = CASES.parent.parent
SETS = {"confirmation.tsv": "calibration", "holdout.tsv": "holdout", "api_check.tsv": "holdout"}


@dataclass(frozen=True)
class Result:
    split: str
    question: str
    expected: frozenset[str]
    source: str
    score: float
    margin: float


def main() -> None:
    chunks = load_chunks(DEFAULT_SOURCE)
    source_products = {chunk.chunk_id: chunk.product for chunk in chunks}
    faq = [
        chunk for chunk in chunks if chunk.chunk_id.startswith("faq-") and chunk.version == "1.0"
    ]
    model = create_encoder("bge")
    vectors = model.passages([chunk.text.split("\n\n", 2)[1] for chunk in faq])
    groups = {product: family for family in PRODUCT_GROUPS.values() for product in family}

    def evaluate(split: str, question: str, expected: frozenset[str], products: set[str]) -> Result:
        scores = vectors @ model.query(question)
        ranking = sorted(
            (i for i, chunk in enumerate(faq) if chunk.product in products),
            key=lambda index: float(scores[index]),
            reverse=True,
        )
        if not ranking:
            return Result(split, question, expected, "", -inf, 0)
        first = ranking[0]
        margin = float(scores[first] - scores[ranking[1]]) if len(ranking) > 1 else 0
        return Result(split, question, expected, faq[first].chunk_id, float(scores[first]), margin)

    rows = []
    for filename, split in SETS.items():
        with (RAG / filename).open(encoding="utf-8") as source:
            for _, question, labels in csv.reader(source, delimiter="	"):
                expected = frozenset(labels.split())
                products = {
                    product
                    for label in expected
                    for product in groups.get(source_products[label], {source_products[label]})
                }
                rows.append(evaluate(split, question, expected, products))
    with CASES.with_name("semantic_negatives.tsv").open(encoding="utf-8") as source:
        for row in csv.DictReader(source, delimiter="	"):
            product = row["product"]
            rows.append(
                evaluate(
                    row["split"], row["question"], frozenset(), set(groups.get(product, {product}))
                )
            )
    for margin in (0.0, 0.02, 0.05, 0.10):
        threshold = nextafter(
            max(
                (
                    r.score
                    for r in rows
                    if r.split == "calibration"
                    and r.source
                    and r.source not in r.expected
                    and r.margin >= margin
                ),
                default=-inf,
            ),
            inf,
        )
        for split in ("calibration", "holdout"):
            selected = [r for r in rows if r.split == split]
            counts = Counter(
                "correct"
                if r.source in r.expected
                else "wrong_answerable"
                if r.expected
                else "false_accept"
                for r in selected
                if r.source and r.score >= threshold and r.margin >= margin
            )
            print(split, f"margin={margin:.2f}", f"threshold={threshold:.6f}", dict(counts))
        if margin == 0:
            for r in rows:
                if (
                    r.split == "holdout"
                    and r.source
                    and r.score >= threshold
                    and r.source not in r.expected
                ):
                    print("false or incorrect:", r.question, r.source, round(r.score, 4))
    print(
        "answerable",
        sum(bool(r.expected) for r in rows),
        "unanswerable",
        sum(not r.expected for r in rows),
    )


if __name__ == "__main__":
    main()
