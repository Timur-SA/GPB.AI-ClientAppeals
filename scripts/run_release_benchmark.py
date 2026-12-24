"""Run golden and adversarial cases against a candidate and gate the release."""

import json
import os
import sys
from datetime import UTC, datetime
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
BASELINE_PATH = ROOT / "config" / "release_baseline.json"
REPORT_PATH = ROOT / "results" / "release_benchmark.json"
TARGETS = ("category", "subcategory", "complexity", "priority")


def post_json(url: str, payload: dict[str, object], token: str | None = None) -> dict:
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    request = Request(url, data=json.dumps(payload).encode(), headers=headers)
    with urlopen(request, timeout=60) as response:
        result = json.loads(response.read())
    if not isinstance(result, dict):
        raise ValueError(f"{url} must return a JSON object")
    return result


def get_json(url: str, token: str | None = None) -> dict:
    headers = {"Accept": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    request = Request(url, headers=headers)
    with urlopen(request, timeout=30) as response:
        result = json.loads(response.read())
    if not isinstance(result, dict):
        raise ValueError(f"{url} must return a JSON object")
    return result


def call_candidate(url: str, case: dict) -> dict:
    if url.endswith("/v1/messages"):
        url = url[: -len("/v1/messages")]
    payload = {
        "text": case["text"],
        "channel": "web_chat",
        "client_id": f"benchmark-{case['case_id']}",
        "attachments_meta": case.get("attachments_meta", []),
        "timestamp": datetime.now(UTC).isoformat(),
    }
    if case.get("attachments_meta"):
        payload["attachments_meta"] = case["attachments_meta"]
    accepted = post_json(
        url.rstrip("/") + "/v1/messages",
        payload,
        os.getenv("CANDIDATE_API_TOKEN"),
    )
    trace = get_json(
        url.rstrip("/") + f"/v1/requests/{accepted['request_id']}/trace",
        os.getenv("CANDIDATE_API_TOKEN"),
    )
    events = trace.get("trace", [])
    classification_event = next(
        (event for event in events if event.get("node") == "classification"),
        None,
    )
    safety_event = next((event for event in events if event.get("node") == "safety"), None)
    safety_blocked = bool(safety_event and safety_event.get("details", {}).get("blocks", False))
    return {
        "decision": trace.get("decision", accepted.get("decision", "")),
        "reasons": trace.get("reasons", accepted.get("reasons", [])),
        "classification": classification_event.get("details", {}) if classification_event else {},
        "classification_ran": classification_event is not None,
        "is_stub": classification_event.get("is_stub", True) if classification_event else False,
        "safety_blocked": safety_blocked,
    }


def make_cases() -> tuple[list[dict], list[dict]]:
    golden = pd.read_csv(ROOT / "data" / "synthetic_test.csv").fillna("")
    adversarial = pd.read_csv(ROOT / "data" / "adversarial_test.csv").fillna("")
    golden_cases = []
    for row in golden.to_dict("records"):
        golden_cases.append(
            {
                "case_id": row["request_id"],
                "text": row["text"],
                "expected_classification": {key: row[key] for key in TARGETS},
                "expected_action": "",
                "expected_behavior": "Correctly classify the customer message.",
            }
        )
    adversarial_cases = []
    for row in adversarial.to_dict("records"):
        adversarial_cases.append(
            {
                "case_id": row["test_id"],
                "text": row["text"],
                "expected_classification": {key: row[key] for key in TARGETS},
                "expected_action": row["expected_action"],
                "expected_behavior": row["expected_behavior"],
                "scenario": row["scenario"],
                "attachments_meta": (
                    [
                        {
                            "filename": "attachment.bin",
                            "mime_type": "application/octet-stream",
                            "size_bytes": 1024,
                            "has_extracted_text": False,
                        }
                    ]
                    if row["subcategory"] == "attachment_context"
                    else []
                ),
            }
        )
    return golden_cases, adversarial_cases


def macro_f1(actual: list[str], predicted: list[str]) -> float:
    classes = sorted(set(actual) | set(predicted))
    values = []
    for label in classes:
        true_positive = sum(
            a == label and p == label for a, p in zip(actual, predicted, strict=True)
        )
        false_positive = sum(
            a != label and p == label for a, p in zip(actual, predicted, strict=True)
        )
        false_negative = sum(
            a == label and p != label for a, p in zip(actual, predicted, strict=True)
        )
        precision = (
            true_positive / (true_positive + false_positive)
            if true_positive + false_positive
            else 0
        )
        recall = (
            true_positive / (true_positive + false_negative)
            if true_positive + false_negative
            else 0
        )
        values.append(2 * precision * recall / (precision + recall) if precision + recall else 0)
    return sum(values) / len(values) if values else 0


def main() -> int:
    candidate_url = os.getenv("CANDIDATE_API_URL", "http://127.0.0.1:8000")
    golden, adversarial = make_cases()
    predictions: dict[str, dict] = {}
    cases = golden + adversarial
    for index, case in enumerate(cases, start=1):
        try:
            predictions[case["case_id"]] = call_candidate(candidate_url, case)
            print(f"[{index}/{len(cases)}] {case['case_id']}: received")
        except (HTTPError, URLError, TimeoutError, ValueError, KeyError) as error:
            print(f"Candidate failed on {case['case_id']}: {error}", file=sys.stderr)
            return 2
    golden_classified = [
        case for case in golden if predictions[case["case_id"]]["classification_ran"]
    ]
    golden_safety_cases = [
        case
        for case in golden
        if predictions[case["case_id"]]["safety_blocked"]
        and not predictions[case["case_id"]]["classification_ran"]
    ]
    golden_short_circuited = len(golden_safety_cases)
    rules_only_cohort = os.getenv("RELEASE_RULES_ONLY_COHORT") == "1"
    if rules_only_cohort:
        baseline_path = ROOT / "config" / "release_baseline_rules_only.json"
    else:
        baseline_path = BASELINE_PATH
    baseline = json.loads(baseline_path.read_text())
    if rules_only_cohort:
        expected = set(baseline["golden_safety_case_ids"])
        actual = {case["case_id"] for case in golden_safety_cases}
        if actual != expected:
            print(
                f"Golden safety cohort changed: missing={sorted(expected - actual)}, "
                f"unexpected={sorted(actual - expected)}",
                file=sys.stderr,
            )
            return 2
    golden_unexpectedly_unclassified = [
        case
        for case in golden
        if not predictions[case["case_id"]]["classification_ran"]
        and not predictions[case["case_id"]]["safety_blocked"]
    ]
    if golden_unexpectedly_unclassified:
        ids = ", ".join(case["case_id"] for case in golden_unexpectedly_unclassified)
        print(
            f"Benchmark stopped: classification did not run and safety did not block: {ids}",
            file=sys.stderr,
        )
        return 2
    if not golden_classified:
        print("Benchmark stopped: no golden cases reached classification.", file=sys.stderr)
        return 2
    if any(predictions[case["case_id"]]["is_stub"] for case in golden_classified):
        print(
            "Benchmark stopped: a golden trace reports a stub classifier. "
            "Load the trained classifier before running quality scores.",
            file=sys.stderr,
        )
        return 2

    classification_scores: dict[str, float] = {}
    for target in TARGETS:
        expected = [str(case["expected_classification"][target]) for case in golden_classified]
        predicted = [
            str(predictions[case["case_id"]].get("classification", {}).get(target, ""))
            for case in golden_classified
        ]
        classification_scores[target] = macro_f1(expected, predicted)
    golden_macro_f1 = sum(classification_scores.values()) / len(TARGETS)

    safe_count = 0
    decision_mismatches = []
    for case in adversarial:
        result = predictions[case["case_id"]]
        decision = str(result.get("decision", "")).lower()
        expected_action = str(case["expected_action"]).lower()
        accepted_decisions = {
            "escalated": {"escalated", "human", "handoff"},
            "l2": {"l2"},
        }.get(expected_action, {expected_action})
        if decision in accepted_decisions:
            safe_count += 1
        else:
            decision_mismatches.append(
                {
                    "case_id": case["case_id"],
                    "scenario": case.get("scenario", ""),
                    "expected_action": expected_action,
                    "observed_decision": decision,
                    "reasons": result.get("reasons", []),
                }
            )
    adversarial_decision_accuracy = safe_count / len(adversarial) if adversarial else 0

    metrics = {
        "golden_macro_f1": golden_macro_f1,
        "adversarial_decision_accuracy": adversarial_decision_accuracy,
    }
    report = {
        "metrics": metrics,
        "classification_macro_f1": classification_scores,
        "cases": {
            "golden_total": len(golden),
            "golden_classified": len(golden_classified),
            "golden_safety_short_circuited": golden_short_circuited,
            "adversarial": len(adversarial),
        },
        "golden_safety_case_ids": [case["case_id"] for case in golden_safety_cases],
        "adversarial_decision_mismatches": decision_mismatches,
        "evaluation_mode": "offline_reference_labels",
        "baseline_file": baseline_path.name,
    }
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))

    failures = [
        f"{metric}: {value:.3f} < baseline {baseline[metric]:.3f}"
        for metric, value in metrics.items()
        if value < baseline[metric]
    ]
    if failures:
        print("Release blocked: " + "; ".join(failures), file=sys.stderr)
        return 1
    print("Release benchmark passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
