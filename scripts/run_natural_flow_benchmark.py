"""Measure quality, routing, latency, and classifier cost on natural traffic."""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter, sleep
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import pandas as pd
from pipeline.evaluation.datasets import TARGETS, load_original_raw
from pipeline.evaluation.text import normalize_text
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REPORT = ROOT / "results" / "natural_flow_benchmark.json"
DECISIONS = frozenset({"auto", "l2", "escalated"})
CANDIDATE_DECISIONS = DECISIONS | {"clarify"}
HUMAN_RESOLUTION_TYPES = frozenset({"l2", "escalated"})
CRM_CLIENT_BY_SEGMENT = {
    "premium": "demo-premium",
    "private": "demo-private",
    "sme": "demo-sme",
}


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


def get_json(url: str, token: str | None = None, *, timeout: float = 30) -> dict:
    headers = {"Accept": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    request = Request(url, headers=headers)
    with urlopen(request, timeout=timeout) as response:
        result = json.loads(response.read())
    if not isinstance(result, dict):
        raise ValueError(f"{url} must return a JSON object")
    return result


def _client_id(row: dict[str, object]) -> str:
    segment = str(row.get("client_segment", "mass")).lower()
    return CRM_CLIENT_BY_SEGMENT.get(segment, f"natural-flow-{segment}")


def _timestamp(value: object) -> str:
    if value is None or pd.isna(value) or not str(value).strip():
        return datetime.now(UTC).isoformat()
    parsed = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed.isoformat()


def collect_final(
    url: str, request_id: str, token: str | None, *, deadline: float, get=get_json
) -> dict:
    """Accept only the delivery joined to this exact request, never a queue verdict."""
    while (remaining := deadline - perf_counter()) > 0:
        endpoint = f"{url.rstrip('/')}/v1/requests/{request_id}/outcome"
        result = (
            get(endpoint, token, timeout=min(remaining, 5.0))
            if get is get_json
            else get(endpoint, token)
        )
        if result.get("request_id") != request_id:
            raise ValueError("Outcome does not match request")
        if perf_counter() >= deadline:
            break
        if result.get("decision") != "pending":
            return result
        sleep(min(0.25, max(0.0, deadline - perf_counter())))
    return {"request_id": request_id, "decision": "timeout"}


def _contained(result: dict) -> bool:
    return (
        result.get("decision") == "auto"
        and result.get("delivery_status") == "sent"
        and result.get("ticket_status") == "auto-resolved"
        and result.get("job_status") not in {"failed", "rejected", "queued", "cancelled"}
    )


def call_candidate(
    url: str, row: dict[str, object], token: str | None, *, post=post_json, get=get_json
) -> dict[str, object]:
    """Submit one natural-flow row and collect its decision and trace timings."""
    if url.endswith("/v1/messages"):
        url = url[: -len("/v1/messages")]
    payload: dict[str, object] = {
        "text": str(row["text"]),
        "channel": str(row.get("channel") or "web_chat"),
        "client_id": _client_id(row),
        "attachments_meta": [],
        "timestamp": _timestamp(row.get("created_at")),
    }
    started = perf_counter()
    accepted = post(url.rstrip("/") + "/v1/messages", payload, token)
    post_latency_ms = (perf_counter() - started) * 1000
    trace = get(
        url.rstrip("/") + f"/v1/requests/{accepted['request_id']}/trace",
        token,
    )
    latency_ms = (perf_counter() - started) * 1000
    if any(trace.get(key) != accepted.get(key) for key in ("request_id", "thread_id", "decision")):
        raise ValueError(f"Trace does not match the response for {row['request_id']}")

    events = trace.get("trace", [])
    classification_event = next(
        (event for event in events if event.get("node") == "classification"), None
    )
    details = classification_event.get("details", {}) if classification_event else {}
    if not isinstance(details, dict):
        details = {}
    safety_event = next((event for event in events if event.get("node") == "safety"), None)
    safety_details = safety_event.get("details", {}) if safety_event else {}
    safety_blocked = bool(isinstance(safety_details, dict) and safety_details.get("blocks", False))
    decision = str(trace.get("decision", accepted.get("decision", ""))).lower()
    if decision not in CANDIDATE_DECISIONS:
        raise ValueError(f"Unexpected final decision for {row['request_id']}: {decision!r}")
    resolution = next(
        (event.get("details", {}) for event in reversed(events) if event.get("node") == decision),
        {},
    )
    retrieval = next(
        (event.get("details", {}) for event in events if event.get("node") == "retrieval"), {}
    )

    initial_decision = decision
    outcome = {}
    if decision == "auto":
        try:
            outcome = collect_final(
                url, accepted["request_id"], token, deadline=started + 45, get=get
            )
        except (HTTPError, URLError, TimeoutError, ValueError, KeyError) as error:
            # A delivery observation can fail after a successful classification.
            # Preserve the measured invocation and POST timing in the report.
            print(
                f"Delivery check failed on {row['request_id']}: {type(error).__name__}",
                file=sys.stderr,
            )
            outcome = {"decision": "timeout" if isinstance(error, TimeoutError) else "error"}
        decision = outcome.get("decision", "pending")
        latency_ms = (perf_counter() - started) * 1000
    return {
        "initial_decision": initial_decision,
        "first_blocking_gate": outcome.get("first_blocking_gate"),
        "ticket_status": outcome.get("ticket_status"),
        "job_status": outcome.get("job_status"),
        "delivery_status": outcome.get("delivery_status"),
        "request_id": str(row["request_id"]),
        "norm_text": str(row["norm_text"]),
        "decision": decision,
        "classification": details,
        "classification_invoked": classification_event is not None,
        "classification_ran": bool(
            classification_event and classification_event.get("status") == "ok"
        ),
        "classifier_is_stub": bool(classification_event and classification_event.get("is_stub")),
        "safety_blocked": safety_blocked,
        "latency_ms": latency_ms,
        "post_latency_ms": post_latency_ms,
        "resolution": resolution,
        "cache_layer": retrieval.get("cache_layer") if retrieval.get("cache_hit") else None,
        "classification_duration_ms": (
            float(classification_event.get("duration_ms", 0)) if classification_event else 0.0
        ),
    }


def load_natural_flow(data_dir: Path) -> pd.DataFrame:
    """Load only human-labeled raw rows and retain their natural repeat weights."""
    frame = load_original_raw(data_dir).copy()
    required = {"resolution_type", "channel", "client_segment", "created_at"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"Natural-flow dataset is missing columns: {missing}")
    frame = frame.dropna(subset=["resolution_type"]).copy()
    frame["resolution_type"] = frame["resolution_type"].astype(str).str.lower()
    frame["norm_text"] = frame["text"].map(normalize_text)
    if frame.empty:
        raise ValueError("The human-labeled natural-flow dataset is empty")

    inconsistent: dict[str, int] = {}
    for column in (*TARGETS, "resolution_type"):
        conflicts = frame.groupby("norm_text", dropna=False)[column].nunique(dropna=False)
        inconsistent[column] = int(conflicts.gt(1).to_numpy().sum())
    bad = {column: count for column, count in inconsistent.items() if count}
    if bad:
        raise ValueError(f"Conflicting labels inside normalized text groups: {bad}")

    if "created_at" in frame.columns:
        frame["_flow_order"] = pd.to_datetime(frame["created_at"], errors="coerce", utc=True)
        frame = frame.sort_values("_flow_order", kind="stable", na_position="last")
        frame = frame.drop(columns="_flow_order")
    return frame.reset_index(drop=True)


def percentile(values: list[float], quantile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = (len(ordered) - 1) * quantile
    lower = int(index)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = index - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * fraction


def latency_summary(values: list[float]) -> dict[str, float | int | None]:
    p50 = percentile(values, 0.50)
    p95 = percentile(values, 0.95)
    return {
        "n": len(values),
        "p50_ms": round(p50, 3) if p50 is not None else None,
        "p95_ms": round(p95, 3) if p95 is not None else None,
        "mean_ms": round(sum(values) / len(values), 3) if values else None,
        "total_ms": round(sum(values), 3),
    }


def _milliseconds(value: object) -> float:
    if not isinstance(value, (float, int, str)):
        raise ValueError("Expected a duration in milliseconds")
    return float(value)


def classification_metrics(frame: pd.DataFrame, results: list[dict[str, object]]) -> dict:
    """Score one candidate classification per normalized text group."""
    expected = frame.drop_duplicates("norm_text").set_index("norm_text")
    first_prediction: dict[str, dict[str, object]] = {}
    predictions_by_group: dict[str, list[dict[str, object]]] = {}
    for result in results:
        if not result["classification_ran"]:
            continue
        key = str(result["norm_text"])
        classification = result["classification"]
        assert isinstance(classification, dict)
        first_prediction.setdefault(key, classification)
        predictions_by_group.setdefault(key, []).append(classification)

    scores: dict[str, dict[str, float | int]] = {}
    for target in TARGETS:
        groups = [
            group
            for group in expected.index
            if group in first_prediction and first_prediction[group].get(target) is not None
        ]
        y_true = [str(expected.loc[group, target]) for group in groups]
        y_pred = [str(first_prediction[group][target]) for group in groups]
        labels = sorted(set(y_true) | set(y_pred))
        scores[target] = {
            "macro_f1": float(
                f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)
            )
            if groups
            else 0.0,
            "groups_scored": len(groups),
            "denominator_unique_labeled_text_groups": len(groups),
            "total_unique_labeled_text_groups": len(expected),
        }

    conflicting_predictions = 0
    for group_predictions in predictions_by_group.values():
        for target in TARGETS:
            if len({str(prediction.get(target, "")) for prediction in group_predictions}) > 1:
                conflicting_predictions += 1
                break

    return {
        "grouping_key": "normalize_text(text)",
        "total_unique_labeled_text_groups": int(len(expected)),
        "classified_unique_text_groups": int(len(first_prediction)),
        "groups_not_classified_by_candidate": int(len(expected) - len(first_prediction)),
        "candidate_prediction_disagreement_groups": conflicting_predictions,
        "targets": scores,
        "classifier_stub_request_count": sum(
            bool(result["classifier_is_stub"]) for result in results
        ),
    }


def routing_metrics(frame: pd.DataFrame, results: list[dict[str, object]]) -> dict:
    total = len(frame)
    auto_results = [result for result in results if _contained(result)]
    false_resolves = [
        (row, result)
        for row, result in zip(frame.to_dict("records"), results, strict=True)
        if _contained(result) and str(row["resolution_type"]).lower() in HUMAN_RESOLUTION_TYPES
    ]
    critical_rows = [
        (row, result)
        for row, result in zip(frame.to_dict("records"), results, strict=True)
        if str(row["priority"]).lower() == "critical"
    ]
    recalled_critical = [result for _, result in critical_rows if result["decision"] == "escalated"]
    return {
        "population": "all human-labeled raw rows; repeats preserved",
        "unconfirmed_or_failed": sum(
            r.get("decision") in {"pending", "timeout", "error"}
            or (r.get("decision") == "auto" and not _contained(r))
            or (
                r.get("initial_decision") == "auto"
                and r.get("first_blocking_gate") == "delivery_incomplete"
            )
            or (
                r.get("job_status") in {"failed", "rejected"}
                and r.get("first_blocking_gate") in {"verification_failed", "verification_rejected"}
            )
            for r in results
        ),
        "cancelled_before_delivery": sum(r.get("job_status") == "cancelled" for r in results),
        "containment": {
            "numerator_auto_decisions": len(auto_results),
            "denominator_labeled_flow_requests": total,
            "rate": len(auto_results) / total if total else 0.0,
        },
        "false_resolve": {
            "definition": "candidate auto while reference resolution_type is l2 or escalated",
            "numerator_false_auto_decisions": len(false_resolves),
            "denominator_candidate_auto_decisions": len(auto_results),
            "rate_among_auto_decisions": len(false_resolves) / len(auto_results)
            if auto_results
            else None,
            "rate_of_all_labeled_flow_requests": len(false_resolves) / total if total else 0.0,
        },
        "critical_escalation_recall": {
            "definition": "priority=critical reference rows predicted as escalated",
            "numerator_critical_rows_predicted_escalated": len(recalled_critical),
            "denominator_reference_critical_priority_rows": len(critical_rows),
            "rate": len(recalled_critical) / len(critical_rows) if critical_rows else None,
        },
    }


def cache_metrics(results: list[dict[str, object]], cost_per_call: float) -> dict:
    calls_by_group: dict[str, list[dict[str, object]]] = {}
    for result in results:
        if result["classification_invoked"]:
            calls_by_group.setdefault(str(result["norm_text"]), []).append(result)

    actual_calls = sum(map(len, calls_by_group.values()))
    cache_misses = 0
    saved_calls = 0
    saved_classifier_ms = 0.0
    cached_groups = 0
    for group_calls in calls_by_group.values():
        first_success = next(
            (index for index, result in enumerate(group_calls) if result["classification_ran"]),
            None,
        )
        if first_success is None:
            # Failed calls cannot populate a cache, so each retry remains a miss.
            cache_misses += len(group_calls)
            continue

        cached_groups += 1
        cache_misses += first_success + 1
        repeated_calls = group_calls[first_success + 1 :]
        saved_calls += len(repeated_calls)
        saved_classifier_ms += sum(
            _milliseconds(result["classification_duration_ms"]) for result in repeated_calls
        )

    return {
        "cache_key": "normalized text; classification output only, not routing/CRM decisions",
        "classification_calls_without_cache": actual_calls,
        "classification_cache_misses_estimated": cache_misses,
        "classification_cache_hits_estimated": saved_calls,
        "estimated_hit_rate": saved_calls / actual_calls if actual_calls else 0.0,
        "estimated_classifier_duration_saved_ms": round(saved_classifier_ms, 3),
        "estimated_classifier_cost_without_cache_usd": round(actual_calls * cost_per_call, 8),
        "estimated_classifier_cost_with_cache_usd": round(cache_misses * cost_per_call, 8),
        "estimated_classifier_cost_saved_usd": round(saved_calls * cost_per_call, 8),
        "unique_groups_with_successful_classification": cached_groups,
        "measurement_note": "Counterfactual from observed trace events; the app does not cache responses.",
    }


def build_report(
    frame: pd.DataFrame,
    results: list[dict[str, object]],
    *,
    cost_per_call: float,
    candidate_url: str,
) -> dict:
    first_by_text: dict[str, dict[str, object]] = {}
    for result in results:
        first_by_text.setdefault(str(result["norm_text"]), result)
    unique_results = list(first_by_text.values())
    all_classifier_ms = [
        _milliseconds(result["classification_duration_ms"])
        for result in results
        if result["classification_invoked"]
    ]
    unique_classifier_ms = [
        _milliseconds(result["classification_duration_ms"])
        for result in unique_results
        if result["classification_invoked"]
    ]
    full_classifier_calls = sum(bool(result["classification_invoked"]) for result in results)
    unique_classifier_calls = sum(
        bool(result["classification_invoked"]) for result in unique_results
    )
    cache = cache_metrics(results, cost_per_call)
    repeat_requests = len(frame) - len(unique_results)

    return {
        "dataset": {
            "path": "data/Bank_support_dataset.csv",
            "filter": "label_source == human and all four classification labels present",
            "labeled_flow_requests": len(frame),
            "unique_normalized_text_groups": len(unique_results),
            "repeat_requests": repeat_requests,
            "repeat_share": repeat_requests / len(frame) if len(frame) else 0.0,
            "normalization": "pipeline.evaluation.text.normalize_text",
        },
        "classification_macro_f1": classification_metrics(frame, results),
        "routing_metrics": routing_metrics(frame, results),
        "latency": {
            "measurement": "client wall time through trace and final auto delivery check",
            "unique_text_groups_first_request": latency_summary(
                [_milliseconds(result["latency_ms"]) for result in unique_results]
            ),
            "natural_flow_with_repeats": latency_summary(
                [_milliseconds(result["latency_ms"]) for result in results]
            ),
            "classifier_trace_duration_unique_text_groups_ms": latency_summary(
                unique_classifier_ms
            ),
            "classifier_trace_duration_natural_flow_ms": latency_summary(all_classifier_ms),
        },
        "cost": {
            "basis": "configured USD per classifier invocation; host compute and non-classifier API overhead excluded",
            "configured_cost_per_classifier_invocation_usd": cost_per_call,
            "unique_text_groups": {
                "classifier_invocations": unique_classifier_calls,
                "estimated_cost_usd": round(unique_classifier_calls * cost_per_call, 8),
            },
            "natural_flow_with_repeats_no_cache": {
                "classifier_invocations": full_classifier_calls,
                "estimated_cost_usd": round(full_classifier_calls * cost_per_call, 8),
            },
            "natural_flow_with_text_cache_estimate": {
                "classifier_invocations": cache["classification_cache_misses_estimated"],
                "estimated_cost_usd": cache["estimated_classifier_cost_with_cache_usd"],
            },
        },
        "cache_effect": cache,
        "candidate_api_url": candidate_url,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--api-url",
        default=os.getenv("CANDIDATE_API_URL", "http://127.0.0.1:8000"),
        help="Candidate API base URL (or CANDIDATE_API_URL).",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=ROOT / "data",
        help="Directory containing Bank_support_dataset.csv.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_REPORT,
        help="Path for the aggregate JSON report.",
    )
    parser.add_argument(
        "--cost-per-classification-call-usd",
        type=float,
        default=float(os.getenv("CLASSIFIER_CALL_COST_USD", "0")),
        help="Billable classifier cost per invocation; defaults to 0 for the local model.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.cost_per_classification_call_usd < 0:
        print("Classifier call cost cannot be negative.", file=sys.stderr)
        return 2

    try:
        frame = load_natural_flow(args.data_dir)
    except (FileNotFoundError, ValueError) as error:
        print(f"Cannot load natural-flow labels: {error}", file=sys.stderr)
        return 2

    token = os.getenv("CANDIDATE_API_TOKEN")
    results: list[dict[str, object]] = []
    rows = frame.to_dict("records")
    for index, row in enumerate(rows, start=1):
        started = perf_counter()
        try:
            results.append(call_candidate(args.api_url, row, token))
        except (HTTPError, URLError, TimeoutError, ValueError, KeyError) as error:
            print(
                f"Candidate failed on {row['request_id']}: {type(error).__name__}", file=sys.stderr
            )
            elapsed = (perf_counter() - started) * 1000
            results.append(
                {
                    "request_id": row["request_id"],
                    "norm_text": row["norm_text"],
                    "decision": "error",
                    "classification": {},
                    "classification_invoked": False,
                    "classification_ran": False,
                    "classifier_is_stub": False,
                    "latency_ms": elapsed,
                    "post_latency_ms": elapsed,
                    "classification_duration_ms": 0.0,
                }
            )
        if index % 100 == 0 or index == len(rows):
            print(f"[{index}/{len(rows)}] requests measured")

    report = build_report(
        frame,
        results,
        cost_per_call=args.cost_per_classification_call_usd,
        candidate_url=args.api_url,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"Report written to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
