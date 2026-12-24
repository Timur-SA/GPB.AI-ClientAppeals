"""Measure the existing safety gate against annotated detector and policy cases."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import median, quantiles
from time import perf_counter_ns

from pipeline.evaluation.safety import evaluate_rule_reasons, load_safety_cases, rule_reasons


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/safety_benchmark.jsonl"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    cases = load_safety_cases(args.data)
    report = {"dataset_sha256": hashlib.sha256(args.data.read_bytes()).hexdigest(), "splits": {}}
    for split in sorted({case.split for case in cases}):
        subset = [case for case in cases if case.split == split]
        timings = []
        predictions = {}
        # Warm the Python/tool validation path before timing.
        rule_reasons(subset[0])
        for case in subset:
            start = perf_counter_ns()
            predictions[case.id] = rule_reasons(case)
            timings.append((perf_counter_ns() - start) / 1e6)
        report["splits"][split] = {
            **evaluate_rule_reasons(subset, predictions),
            "latency_ms": {
                "p50": median(timings),
                "p95": quantiles(timings, n=20, method="inclusive")[18]
                if len(timings) > 1
                else timings[0],
            },
            "predictions": predictions,
        }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
