"""Measure explicit evidence checks against MiniLM's ranked candidates."""

import argparse
import csv
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline.retrieval.chunks import DEFAULT_SOURCE, load_chunks
from scripts.evaluate_gpb58 import CASES
from scripts.gpb58_rule_baseline import supported_excerpt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ranked", type=Path)
    parser.add_argument("--cases", type=Path, default=CASES)
    args = parser.parse_args()
    with args.cases.open(encoding="utf-8", newline="") as source:
        cases = {row["id"]: row for row in csv.DictReader(source, delimiter="\t")}
    chunks = {chunk.chunk_id: chunk for chunk in load_chunks(DEFAULT_SOURCE)}
    rows = [json.loads(line) for line in args.ranked.read_text(encoding="utf-8").splitlines()]
    if {row["id"] for row in rows} != cases.keys() or len(rows) != len(cases):
        parser.error("Набор результатов не совпадает с набором вопросов")
    correct = wrong = missed = 0
    for row in rows:
        case = cases[row["id"]]
        expected = set() if case["expected"] == "-" else set(case["expected"].split())
        if set(row["expected"]) != expected:
            parser.error(f"{row['id']}: метки не совпадают")
        for candidate in row["rerank_3"]:
            span = supported_excerpt(
                case["question"],
                chunks[candidate["id"]],
                candidate["score"],
                version=case["version"],
            )
            if span is None:
                continue
            supported = candidate["id"] in expected
            correct += supported
            wrong += not supported
            print(
                f"{row['id']} {'supported' if supported else 'unsupported'} {candidate['id']}: {span!r}"
            )
            missed += bool(expected) and not supported
            break
        else:
            missed += bool(expected)
    print(f"correct={correct} wrong={wrong} missed={missed}")


if __name__ == "__main__":
    main()
