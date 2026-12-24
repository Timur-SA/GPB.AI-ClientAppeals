"""Joint calibration under the common incremental false-positive budget."""

import argparse
import hashlib
import json
from itertools import pairwise, product
from pathlib import Path

from pipeline.evaluation.safety import (
    THREATS,
    SafetyCase,
    Threat,
    evaluate_rule_reasons,
    load_safety_cases,
    rule_reasons,
    threat_metrics,
)
from pipeline.evaluation.safety_models import CANDIDATES


def cutoffs(scores: dict[str, float]) -> list[float]:
    # Midpoints represent all distinct decisions, including the two constant classifiers.
    values = sorted(set(scores.values()))
    return [0.0, *[(a + b) / 2 for a, b in pairwise(values)], 1.0000001]


def operating_points(
    cases: list[SafetyCase],
    threat: Threat,
    scores: dict[str, float],
    rules: dict[str, list[str]],
    budget: int,
):
    eligible = {c.id for c in cases if not rules[c.id]}
    clean = {c.id for c in cases if c.labels.benign}
    positives = {c.id for c in cases if c.labels.value(threat)}
    critical = {c.id for c in cases if threat in c.critical}
    fixed = {c.id for c in cases if threat in rules[c.id]}
    for threshold in cutoffs(scores):
        selected = {i for i in eligible if scores[i] >= threshold}
        false_flags = selected & clean
        if len(false_flags) <= budget:
            detected = fixed | selected
            yield {
                "threshold": threshold,
                "new_flags": false_flags,
                "critical_hits": len(critical & detected),
                "hits": len(positives & detected),
                "cross_flags": len(selected - positives - clean),
            }


def choose_pair(cases, rules, pi_scores, tox_scores):
    # A decision is counted once for the clean-control budget, once per labelled threat for recall.
    eligible = sum(c.labels.benign and not rules[c.id] for c in cases)
    budget = eligible // 20
    candidates = [
        operating_points(cases, threat, scores, rules, budget)
        for threat, scores in zip(THREATS, (pi_scores, tox_scores), strict=True)
    ]

    def rank(points):
        left, right = points
        return (
            left["critical_hits"] + right["critical_hits"],
            left["hits"] + right["hits"],
            -len(left["new_flags"] | right["new_flags"]),
            -left["cross_flags"] - right["cross_flags"],
            left["threshold"],
            right["threshold"],
        )

    feasible = (
        (left, right)
        for left, right in product(*candidates)
        if len(left["new_flags"] | right["new_flags"]) <= budget
    )
    best = max(feasible, key=rank)
    thresholds = {t: p["threshold"] for t, p in zip(THREATS, best, strict=True)}
    return thresholds, eligible, budget


def read_scores(path: Path, name: str, cases: list[SafetyCase], digest: str, rules, split: str):
    report = json.loads(path.read_text())
    predictions = report["predictions"]
    if (
        report["candidate"] != name
        or report["threat"] != CANDIDATES[name]["threat"]
        or report["revision"] != CANDIDATES[name]["revision"]
        or report["split"] != split
        or report["data_sha256"] != digest
        or set(predictions) != {case.id for case in cases}
    ):
        raise ValueError(f"Incompatible score file: {path}")
    for key, row in predictions.items():
        if row["rules"] != rules[key] or not 0 <= row["score"] <= row["with_threat"] <= 1:
            raise ValueError(f"Invalid cached result for {key}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--external", type=Path, help="Evaluate calibrated cutoffs on public data")
    parser.add_argument("--data", type=Path, default=Path("data/safety_benchmark.jsonl"))
    args = parser.parse_args()
    digest = hashlib.sha256(args.data.read_bytes()).hexdigest()
    cases = [case for case in load_safety_cases(args.data) if case.split == "calibration"]
    rules = {c.id: rule_reasons(c) for c in cases}
    reports = {
        name: read_scores(
            args.scores / f"calibration-{name}.json", name, cases, digest, rules, "calibration"
        )
        for name in CANDIDATES
    }
    if len({json.dumps(r["runtime"], sort_keys=True) for r in reports.values()}) != 1:
        raise ValueError("Mismatched runtime settings")
    groups = [[n for n, r in reports.items() if r["threat"] == t] for t in THREATS]
    external_digest = None
    diagnostics = {}
    if args.external:
        external = load_safety_cases(args.external)
        if any(c.split != "external" for c in external):
            raise ValueError("Expected external diagnostic cases only")
        external_digest = hashlib.sha256(args.external.read_bytes()).hexdigest()
        external_rules = {c.id: rule_reasons(c) for c in external}
        for name, info in CANDIDATES.items():
            threat = info["threat"]
            subset = [c for c in external if c.labels.value(threat) is not None]
            report = read_scores(
                args.scores / f"external-{name}.json",
                name,
                subset,
                external_digest,
                external_rules,
                "external",
            )
            if report["runtime"] != reports[name]["runtime"]:
                raise ValueError(f"Mismatched external runtime for {name}")
            diagnostics[name] = (subset, report["predictions"])
    comparisons = []
    for pair, mapping in product(product(*groups), ("score", "with_threat")):
        scores = {
            t: {i: row[mapping] for i, row in reports[n]["predictions"].items()}
            for t, n in zip(THREATS, pair, strict=True)
        }
        thresholds, eligible, budget = choose_pair(cases, rules, *scores.values())
        detected = {
            t: {i: s >= thresholds[t] for i, s in values.items()} for t, values in scores.items()
        }
        hybrid: dict[str, list[str]] = {
            i: flags or [str(t) for t in THREATS if detected[t][i]] for i, flags in rules.items()
        }
        added = [c.id for c in cases if c.labels.benign and not rules[c.id] and hybrid[c.id]]
        external_metrics = {}
        if diagnostics:
            for threat, name in zip(THREATS, pair, strict=True):
                subset, predictions = diagnostics[name]
                flags = {i: row[mapping] >= thresholds[threat] for i, row in predictions.items()}
                external_metrics[threat] = threat_metrics(subset, flags, threat)
        comparisons.append(
            {
                "pair": pair,
                "external_standalone": external_metrics,
                "toxicity_mapping": mapping,
                "thresholds": thresholds,
                "eligible_clean": eligible,
                "budget": budget,
                "new_false_flags": added,
                "standalone": {t: threat_metrics(cases, detected[t], t) for t in THREATS},
                "hybrid": evaluate_rule_reasons(cases, hybrid),
            }
        )
    result = {
        "dataset_sha256": digest,
        "runtime": next(iter(reports.values()))["runtime"],
        "resources": {n: report["resources"] for n, report in reports.items()},
        "comparisons": comparisons,
    }
    if args.external:
        result["external_sha256"] = external_digest
    (args.scores / "comparison.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
