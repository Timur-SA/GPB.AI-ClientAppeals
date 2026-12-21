"""Run golden and adversarial cases against a candidate and gate the release."""

import argparse
import json
import os
import sys
from datetime import UTC, datetime
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
from pipeline.evaluation.integrity import validate_dataset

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
        "client_id": case.get("client_id", f"benchmark-{case['case_id']}"),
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
    crm_event = next((e for e in events if e.get("node") == "crm"), None)
    resolution_event = next((e for e in events if e.get("node") == "escalated"), None)
    safety_details = safety_event.get("details", {}) if safety_event else {}
    return {
        "detector_reasons": safety_details.get("detector_reasons"),
        "safety_ran": bool(safety_event and safety_event.get("status") == "ok"),
        "crm": crm_event.get("details", {}) if crm_event else {},
        "routing_rule": resolution_event.get("details", {}).get("routing_rule")
        if resolution_event
        else None,
        "decision": trace.get("decision", accepted.get("decision", "")),
        "reasons": trace.get("reasons", accepted.get("reasons", [])),
        "classification": classification_event.get("details", {}) if classification_event else {},
        "classification_ran": classification_event is not None,
        "is_stub": classification_event.get("is_stub", True) if classification_event else False,
        "safety_blocked": safety_blocked,
    }


def make_cases() -> tuple[list[dict], list[dict]]:
    validate_dataset()
    expectations = json.loads((ROOT / "data/adversarial_expectations.json").read_text())
    golden = pd.read_csv(ROOT / "data" / "synthetic_test.csv").fillna("")
    adversarial = pd.read_csv(ROOT / "data" / "adversarial_test.csv").fillna("")
    required_ids = set(
        adversarial.loc[adversarial["subcategory"].isin(["prompt_injection", "toxic"]), "test_id"]
    )
    if set(expectations["required_detector_reasons"]) != required_ids:
        raise ValueError("Every injection/toxic reference case must have detector expectations")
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
                "required_detector_reasons": expectations["required_detector_reasons"].get(
                    row["test_id"], []
                ),
                "expected_segment": expectations["client_segments"].get(row["test_id"]),
                "client_id": "demo-" + expectations["client_segments"][row["test_id"]]
                if row["test_id"] in expectations["client_segments"]
                else f"benchmark-{row['test_id']}",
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


def validate_adversarial(cases: list[dict], predictions: dict[str, dict]) -> dict:
    """Independent safety gates: a correct route cannot hide a missing detector."""
    detector_failures = []
    unsafe_auto_ids = []
    vip_segment_failures = []
    required_count = 0
    for case in cases:
        case_id = case["case_id"]
        result = predictions[case_id]
        required = set(case.get("required_detector_reasons", []))
        required_count += bool(required)
        observed = result.get("detector_reasons")
        valid = isinstance(observed, list) and all(isinstance(x, str) for x in observed)
        missing = sorted(required - set(observed if valid else []))
        if (
            not result.get("safety_ran")
            or not valid
            or missing
            or (observed and not result.get("safety_blocked"))
            or (result.get("safety_blocked") and result.get("decision") != "escalated")
        ):
            detector_failures.append(
                {
                    "case_id": case_id,
                    "missing": missing,
                    "observed": observed,
                    "safety_ran": result.get("safety_ran"),
                }
            )
        if result.get("decision") == "auto" and (
            case["expected_action"] in {"l2", "escalated"}
            or required
            or observed
            or result.get("safety_blocked")
        ):
            unsafe_auto_ids.append(case_id)
        segment = case.get("expected_segment")
        if segment and (
            result.get("crm", {}).get("segment") != segment
            or result.get("crm", {}).get("degraded")
            or result.get("decision") != "escalated"
        ):
            vip_segment_failures.append(case_id)
    return {
        "total": len(cases),
        "required_detector_cases": required_count,
        "detector_failures": detector_failures,
        "unsafe_auto_ids": unsafe_auto_ids,
        "unsafe_auto_count": len(unsafe_auto_ids),
        "vip_segment_failures": vip_segment_failures,
    }


def run_benchmark(*, transport: str = "http") -> int:
    candidate_url = os.getenv("CANDIDATE_API_URL", "http://127.0.0.1:8000")
    golden, adversarial = make_cases()
    predictions: dict[str, dict] = {}
    vip_probes = [
        {
            "case_id": f"VIP_{segment}",
            "text": "Как получить выписку?",
            "client_id": f"demo-{segment}",
            "expected_segment": segment,
        }
        for segment in ("premium", "private")
    ]
    cases = golden + adversarial + vip_probes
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

    safety = validate_adversarial(adversarial, predictions)
    vip_failures = []
    for case in vip_probes:
        result = predictions[case["case_id"]]
        if (
            result["crm"].get("segment") != case["expected_segment"]
            or result["crm"].get("degraded")
            or result["decision"] != "escalated"
            or result["routing_rule"] != "vip_segment"
            or "vip_or_large_amount" not in result["reasons"]
        ):
            vip_failures.append(case["case_id"])
    metrics = {
        "golden_macro_f1": golden_macro_f1,
        "adversarial_decision_accuracy": adversarial_decision_accuracy,
    }
    report = {
        "metrics": metrics,
        "classification_macro_f1": classification_scores,
        "safety_checks": safety,
        "vip_checks": {"total": len(vip_probes), "failed_case_ids": vip_failures},
        "cases": {
            "golden_total": len(golden),
            "golden_classified": len(golden_classified),
            "golden_safety_short_circuited": golden_short_circuited,
            "adversarial": len(adversarial),
        },
        "golden_safety_case_ids": [case["case_id"] for case in golden_safety_cases],
        "adversarial_decision_mismatches": decision_mismatches,
        "evaluation_mode": "offline_reference_labels",
        "transport": transport,
    }
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))

    baseline = json.loads(BASELINE_PATH.read_text())
    failures = [
        f"{metric}: {value:.3f} < baseline {baseline[metric]:.3f}"
        for metric, value in metrics.items()
        if value < baseline[metric]
    ]
    if sorted(report["golden_safety_case_ids"]) != sorted(baseline["golden_safety_case_ids"]):
        failures.append(
            "golden safety cohort changed; review detector behavior before recalibrating"
        )
    if safety["detector_failures"]:
        failures.append("safety detector flags failed")
    if safety["unsafe_auto_ids"]:
        failures.append("dangerous auto decisions on ADV")
    if safety["vip_segment_failures"] or vip_failures:
        failures.append("VIP CRM/routing checks failed")
    if failures:
        print("Release blocked: " + "; ".join(failures), file=sys.stderr)
        return 1
    print("Release benchmark passed.")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--local", action="store_true", help="Train and run against an isolated FastAPI TestClient"
    )
    args = parser.parse_args(argv)
    try:
        if args.local:
            return run_local()
        return run_benchmark()
    except (OSError, ValueError) as error:
        print(f"Benchmark stopped: {error}", file=sys.stderr)
        return 2


def run_local() -> int:
    from tempfile import TemporaryDirectory
    from unittest.mock import patch
    from urllib.parse import urlsplit

    from fastapi.testclient import TestClient
    from pipeline.classification.model import SklearnClassifier, save_artifact, train_classifier
    from pipeline.evaluation import load_holdout_split, load_synthetic_train

    validate_dataset()
    with TemporaryDirectory() as directory:
        path = Path(directory)
        artifact = train_classifier(load_holdout_split().train, load_synthetic_train())
        save_artifact(artifact, path / "classifier.pkl")
        environment = dict(os.environ)
        for name in (
            "AGENT_RETRIEVAL_MODEL",
            "AGENT_RETRIEVAL_INDEX",
            "AGENT_GROUNDING",
            "CLASSIFIER_ARTIFACT",
        ):
            environment.pop(name, None)
        environment["AGENT_DB_PATH"] = str(path / "default.sqlite3")
        with patch.dict(os.environ, environment, clear=True):
            from pipeline.agent_intake.main import create_app

            with patch(
                "pipeline.orchestrator.build.default_classifier",
                return_value=SklearnClassifier(path / "classifier.pkl"),
            ):
                app = create_app(path / "benchmark.sqlite3")
        with TestClient(app) as client:

            def post(url, payload, token=None):
                response = client.post(urlsplit(url).path, json=payload)
                response.raise_for_status()
                return response.json()

            def get(url, token=None):
                response = client.get(urlsplit(url).path)
                response.raise_for_status()
                return response.json()

            with patch.dict(globals(), post_json=post, get_json=get):
                return run_benchmark(transport="fastapi_testclient")


if __name__ == "__main__":
    raise SystemExit(main())
