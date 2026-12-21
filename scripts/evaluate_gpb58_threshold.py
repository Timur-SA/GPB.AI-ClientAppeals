"""Measure source admission on the saved GPB-58 reranker scores."""

import argparse
import csv
import json
import re
import sys
from dataclasses import dataclass
from math import inf, isfinite, nextafter
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.evaluate_gpb58 import CASES

# Experimental rule. These cues need review on real traffic before use in the graph.
_PERSONAL_REQUEST = re.compile(
    r"\bмо[ейимяё]\w*\s+(?:(?:дебетов\w*|кредитн\w*|конкретн\w*)\s+)?"
    r"(?:догово\w*|карт\w*|покуп\w*|сч[её]т\w*|кредит\w*|жалоб\w*)\b"
    r"|\b(?:какую|какой)\s+точн\w*\s+ставк\w*\s+мне\b"
    r"|\bкакой\s+номер\s+телефона\s+сейчас\s+привязан\b"
    r"|\bмоя\s+последн\w*\s+оплат\w*\b"
    r"|\bкакой\s+сотрудник\s+рассматривает\b"
    r"|\bточное\s+время\s+ответа\s+оператора\b",
    re.IGNORECASE,
)
_EXPLICIT_MISSING_DETAIL = re.compile(
    r"\bне\s+уточнил[аи]?\b|\bнет\s+текста\s+ошибки\b", re.IGNORECASE
)


def extra_check(question: str) -> str | None:
    if _PERSONAL_REQUEST.search(question):
        return "personal_data_required"
    if _EXPLICIT_MISSING_DETAIL.search(question):
        return "clarification_needed"
    return None


@dataclass(frozen=True)
class Sample:
    split: str
    question: str
    score: float
    top_is_supported: bool
    has_source: bool


def read_samples(path: Path, case_path: Path = CASES) -> list[Sample]:
    with case_path.open(encoding="utf-8", newline="") as source:
        cases = {row["id"]: row for row in csv.DictReader(source, delimiter="\t")}
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    if len(rows) != len(cases) or {row["id"] for row in rows} != cases.keys():
        raise ValueError("JSONL must contain exactly one result per control question")
    if len({(row["model"], row["revision"]) for row in rows}) != 1:
        raise ValueError("Expected results from one pinned reranker")
    samples = []
    for row in rows:
        case = cases[row["id"]]
        expected = set() if case["expected"] == "-" else set(case["expected"].split())
        if row["split"] != case["split"] or set(row["expected"]) != expected:
            raise ValueError(f"{row['id']}: labels do not match cases.tsv")
        top = next(iter(row["rerank_3"]), None)
        if top and not isfinite(top["score"]):
            raise ValueError(f"{row['id']}: non-finite score")
        samples.append(
            Sample(
                case["split"],
                case["question"],
                top["score"] if top else -inf,
                bool(top and top["id"] in expected),
                bool(expected),
            )
        )
    return samples


def eligible(sample: Sample, use_rules: bool) -> bool:
    return isfinite(sample.score) and (not use_rules or extra_check(sample.question) is None)


def measure(samples: list[Sample], threshold: float, use_rules: bool) -> tuple[int, int, int]:
    correct = wrong = missed = 0
    for sample in samples:
        accepted = eligible(sample, use_rules) and sample.score >= threshold
        correct += accepted and sample.top_is_supported
        wrong += accepted and not sample.top_is_supported
        missed += sample.has_source and not (accepted and sample.top_is_supported)
    return correct, wrong, missed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--stress-results", type=Path)
    parser.add_argument("--stress-cases", type=Path, default=CASES.with_name("stress.tsv"))
    args = parser.parse_args()
    samples = read_samples(args.results)
    stress = read_samples(args.stress_results, args.stress_cases) if args.stress_results else []
    calibration = [sample for sample in samples if sample.split == "calibration"]
    holdout = [sample for sample in samples if sample.split == "holdout"]

    for use_rules in (False, True):
        # Lowest threshold that rejects every eligible unsupported answer in calibration.
        largest_wrong = max(
            (
                sample.score
                for sample in calibration
                if eligible(sample, use_rules) and not sample.top_is_supported
            ),
            default=-inf,
        )
        threshold = nextafter(largest_wrong, inf) if isfinite(largest_wrong) else -inf
        print(f"rules={use_rules}: calibration threshold={threshold:.17g}")
        print("  threshold                 calibration           holdout          stress")
        print("  correct/wrong/missed:")
        for value in dict.fromkeys((-inf, -2.0, 0.0, 1.0, 2.0, 3.0, 4.0, threshold)):
            print(
                f"  {value:<25.17g} {measure(calibration, value, use_rules)!s:<21}"
                f" {measure(holdout, value, use_rules)!s:<16}"
                f" {measure(stress, value, use_rules) if stress else '—'}"
            )


if __name__ == "__main__":
    main()
