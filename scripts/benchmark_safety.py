"""Measure one pinned detector per process. Reserve the final test for the frozen pipeline."""

import argparse
import hashlib
import json
import os
import platform
import resource
import sys
from pathlib import Path
from statistics import median, quantiles
from time import perf_counter_ns

from pipeline.evaluation.safety import load_safety_cases, rule_reasons
from pipeline.evaluation.safety_models import (
    CANDIDATES,
    OVERLAP,
    WINDOW,
    WINDOW_BATCH,
    LocalDetector,
    verify_files,
)


def peak_mib() -> float:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / (1024**2 if sys.platform == "darwin" else 1024)


def distribution(times: list[float]) -> dict[str, float]:
    return {
        "n": len(times),
        "p50_ms": median(times),
        "p95_ms": quantiles(times, n=20, method="inclusive")[18] if len(times) > 1 else times[0],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=CANDIDATES)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("data/safety_benchmark.jsonl"))
    parser.add_argument(
        "--split",
        choices=[
            "calibration",
            "external",
            "domain_control",
            "domain_attack",
            "original_template",
            "original_variant",
        ],
        default="calibration",
    )
    args = parser.parse_args()
    info = CANDIDATES[args.name]
    threat = info["threat"]
    cases = [
        case
        for case in load_safety_cases(args.data)
        if case.split == args.split and case.labels.value(threat) is not None
    ]
    if not cases:
        parser.error("No applicable cases in selected split")
    directory = args.weights / args.name
    size = verify_files(directory, args.name)
    rules = {case.id: rule_reasons(case) for case in cases}
    before = peak_mib()
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    start = perf_counter_ns()
    import torch
    import transformers

    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    detector = LocalDetector(directory, args.name)
    loaded = perf_counter_ns()
    detector.score(cases[0])
    ready = perf_counter_ns()
    predictions = {}
    first_scores: dict[str, tuple[float, float]] = {}
    rounds = 3 if args.split == "calibration" else 1
    timings = []
    for _ in range(rounds):
        for case in cases:
            start_case = perf_counter_ns()
            score, with_threat, windows = detector.score(case)
            duration = (perf_counter_ns() - start_case) / 1e6
            first, alternative = first_scores.setdefault(case.id, (score, with_threat))
            if max(abs(first - score), abs(alternative - with_threat)) > 1e-6:
                raise RuntimeError(f"Unstable score for {case.id}")
            timings.append(duration)
            predictions[case.id] = {
                "score": score,
                "with_threat": with_threat,
                "windows": windows,
                "rules": rules[case.id],
            }
    report = {
        "candidate": args.name,
        "revision": info["revision"],
        "repo": info["repo"],
        "split": args.split,
        "threat": threat,
        "data_sha256": hashlib.sha256(args.data.read_bytes()).hexdigest(),
        "runtime": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "threads": torch.get_num_threads(),
            "device": "cpu",
            "dtype": "float32",
            "window": WINDOW,
            "overlap": OVERLAP,
            "window_batch": WINDOW_BATCH,
        },
        "resources": {
            "files_mib": size / 1024**2,
            "load_ms": (loaded - start) / 1e6,
            "first_request_ms": (ready - loaded) / 1e6,
            "peak_rss_mib": peak_mib(),
            "baseline_peak_mib": before,
            "rounds": rounds,
            **distribution(timings),
        },
        "predictions": predictions,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"{args.split}-{args.name}.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)
    print(args.name, args.split, len(cases), report["resources"])


if __name__ == "__main__":
    main()
