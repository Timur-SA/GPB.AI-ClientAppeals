"""Compare admission methods on fixed search candidates and calibration labels."""

import argparse
import csv
import json
import sys
from dataclasses import dataclass
from math import inf, isfinite, nextafter
from pathlib import Path
from statistics import median
from time import perf_counter

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline.retrieval.chunks import DEFAULT_SOURCE, load_chunks
from pipeline.retrieval.reranker import EnglishRussianMiniLMReranker
from scripts.evaluate_gpb58 import CASES
from scripts.gpb58_extractive_qa import ExtractiveQA
from scripts.gpb58_rule_baseline import evidence_span


@dataclass(frozen=True)
class Admission:
    split: str
    expected: frozenset[str]
    source: str
    score: float


def summarize(name: str, rows: list[Admission]) -> None:
    max_wrong = max(
        (
            r.score
            for r in rows
            if r.split == "calibration" and r.source and r.source not in r.expected
        ),
        default=-inf,
    )
    threshold = nextafter(max_wrong, inf) if isfinite(max_wrong) else -inf
    print(f"{name}: threshold={threshold:.6g}")
    for split in dict.fromkeys(r.split for r in rows):
        selected = [r for r in rows if r.split == split]
        admitted = [r for r in selected if r.source and r.score >= threshold]
        correct = sum(r.source in r.expected for r in admitted)
        false = sum(not r.expected for r in admitted)
        wrong = len(admitted) - correct - false
        positives = sum(bool(r.expected) for r in selected)
        negatives = len(selected) - positives
        print(
            f"  {split}: correct={correct}/{positives}, false={false}/{negatives}, wrong_source={wrong}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results", nargs=2, action="append", required=True, metavar=("CASES", "JSONL")
    )
    parser.add_argument("--sentence-check", action="store_true")
    parser.add_argument("--qa-model", type=Path, help="Local extractive QA model snapshot")
    args = parser.parse_args()
    chunks = {c.chunk_id: c for c in load_chunks(DEFAULT_SOURCE)}
    methods: dict[str, list[Admission]] = {"score": [], "score_margin": [], "rules": []}
    model = EnglishRussianMiniLMReranker() if args.sentence_check else None
    if model:
        methods["paragraph"] = []
    qa = None
    if args.qa_model:
        qa = ExtractiveQA(args.qa_model)
        methods["extractive_qa"] = []
    timings = []
    qa_timings = []
    model_versions = set()
    for case_path, result_path in args.results:
        with Path(case_path).open(encoding="utf-8", newline="") as source:
            cases = {r["id"]: r for r in csv.DictReader(source, delimiter="\t")}
        ranked = [json.loads(line) for line in Path(result_path).read_text().splitlines()]
        if len(ranked) != len(cases) or {r["id"] for r in ranked} != cases.keys():
            raise ValueError("Result and case IDs differ")
        for row in ranked:
            case = cases[row["id"]]
            expected = (
                frozenset() if case["expected"] == "-" else frozenset(case["expected"].split())
            )
            if expected != frozenset(row["expected"]) or case["split"] != row["split"]:
                raise ValueError("Result and case labels differ")
            model_versions.add((row["model"], row["revision"]))
            split = (
                case["split"]
                if Path(case_path).resolve() == CASES.resolve()
                else Path(case_path).stem
            )
            hits = row["rerank_3"]
            if any(not isfinite(hit["score"]) for hit in hits):
                raise ValueError("Invalid reranker score")
            top = hits[0] if hits else {"id": "", "score": -inf}
            margin = top["score"] - hits[1]["score"] if len(hits) > 1 else 0.0
            methods["score"].append(Admission(split, expected, str(top["id"]), float(top["score"])))
            methods["score_margin"].append(Admission(split, expected, str(top["id"]), margin))
            supported = next(
                (
                    h["id"]
                    for h in hits
                    if evidence_span(case["question"], chunks[h["id"]], version=case["version"])
                ),
                "",
            )
            methods["rules"].append(
                Admission(split, expected, supported, 1.0 if supported else -inf)
            )
            if model:
                passages = [
                    (h["id"], p.strip())
                    for h in hits
                    for p in chunks[h["id"]].text.split("\n\n")
                    if p.strip()
                ]
                start = perf_counter()
                scores = model.score(case["question"], [p for _, p in passages]) if passages else []
                timings.append((perf_counter() - start) * 1000)
                best = max(zip(scores, passages, strict=True), default=(-inf, ("", "")))
                methods["paragraph"].append(Admission(split, expected, best[1][0], best[0]))
            if qa is not None:
                start = perf_counter()
                answers = []
                for hit in hits:
                    context = chunks[hit["id"]].text
                    score, excerpt = qa.extract(case["question"], context)
                    if excerpt and isfinite(score) and score > 0:
                        answers.append((score, hit["id"], excerpt))
                qa_timings.append((perf_counter() - start) * 1000)
                score, source, excerpt = max(answers, default=(-inf, "", ""))
                methods["extractive_qa"].append(Admission(split, expected, source, score))
                print(f"QA {case['id']} {source} {score:.5g}: {excerpt!r}")
    if len(model_versions) != 1:
        raise ValueError("Compare one pinned reranker per invocation")
    for name, rows in methods.items():
        if not any(row.split == "calibration" for row in rows):
            raise ValueError("Calibration cases are required")
        summarize(name, rows)
    if qa_timings:
        print(f"Extractive QA median: {median(qa_timings):.1f} ms (additional inference)")
    if timings:
        print(f"Paragraph scoring median: {median(timings):.1f} ms (additional inference)")


if __name__ == "__main__":
    main()
