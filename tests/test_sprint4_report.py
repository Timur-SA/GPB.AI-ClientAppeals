import pandas as pd
import pytest
from scripts.run_natural_flow_benchmark import call_candidate, routing_metrics


def test_clarify_is_neither_auto_nor_successful_critical_escalation():
    frame = pd.DataFrame([{"resolution_type": "escalated", "priority": "critical"}])
    report = routing_metrics(frame, [{"decision": "clarify"}])

    assert report["containment"]["rate"] == 0
    assert report["false_resolve"]["rate_among_auto_decisions"] is None
    assert report["critical_escalation_recall"]["rate"] == 0


def test_false_resolve_uses_all_auto_as_denominator():
    frame = pd.DataFrame(
        [
            {"resolution_type": "l2", "priority": "normal"},
            {"resolution_type": "auto", "priority": "low"},
            {"resolution_type": "escalated", "priority": "critical"},
        ]
    )
    report = routing_metrics(
        frame,
        [
            {"decision": value, "delivery_status": "sent", "ticket_status": "auto-resolved"}
            for value in ("auto", "auto", "escalated")
        ],
    )

    assert report["false_resolve"]["rate_among_auto_decisions"] == 1 / 2
    assert report["false_resolve"]["rate_of_all_labeled_flow_requests"] == 1 / 3
    assert report["critical_escalation_recall"]["rate"] == 1


def test_candidate_rejects_mismatched_trace():
    row: dict[str, object] = {"request_id": "row", "norm_text": "example", "text": "Example"}
    accepted = {"request_id": "request", "thread_id": "thread", "decision": "clarify"}

    def post(url, payload, token):
        return accepted

    def get(url, token):
        return {**accepted, "decision": "auto", "trace": []}

    with pytest.raises(ValueError, match="Trace does not match"):
        call_candidate("http://testserver", row, None, post=post, get=get)


def test_live_collector_requires_matching_sent_and_closed_evidence():
    from time import perf_counter

    from scripts.run_natural_flow_benchmark import collect_final

    now = perf_counter()
    statuses: list[dict[str, object]] = [
        {"decision": "auto"},
        {"decision": "auto", "ticket_status": "queued"},
        {"decision": "auto", "job_status": "ready"},
        {
            "decision": "auto",
            "ticket_status": "auto-resolved",
            "delivery_status": "sent",
            "job_status": "failed",
        },
        {"decision": "auto", "ticket_status": "auto-resolved", "delivery_status": "sent"},
        collect_final("", "key", None, deadline=now - 1),
    ]
    rows = pd.DataFrame([{"resolution_type": "l2", "priority": "normal"}] * len(statuses))
    metrics = routing_metrics(rows, statuses)
    assert metrics["containment"]["rate"] == 1 / 6
    assert metrics["false_resolve"]["denominator_candidate_auto_decisions"] == 1
    with pytest.raises(ValueError, match="Outcome"):
        collect_final("", "key", None, deadline=now + 10, get=lambda *_: {"request_id": "other"})


def test_outcome_timeout_retains_classifier_observations_and_post_time(monkeypatch):
    from scripts import run_natural_flow_benchmark as benchmark

    row: dict[str, object] = {"request_id": "row", "norm_text": "example", "text": "Example"}
    accepted = {"request_id": "request", "thread_id": "thread", "decision": "auto"}
    classification = {
        "node": "classification",
        "status": "ok",
        "duration_ms": 2,
        "details": {"category": "cards"},
    }

    def get(url, token):
        if url.endswith("/outcome"):
            raise TimeoutError
        return {**accepted, "trace": [classification]}

    times = iter([0.0, 0.01, 0.02, 0.03, 0.4])
    monkeypatch.setattr(benchmark, "perf_counter", lambda: next(times))
    result = call_candidate("http://testserver", row, None, post=lambda *_: accepted, get=get)
    assert result["decision"] == "timeout" and result["initial_decision"] == "auto"
    assert result["classification_ran"] and result["classification_invoked"]
    assert result["classification"] == classification["details"]
    assert result["classification_duration_ms"] == 2
    assert result["post_latency_ms"] == 10 and result["latency_ms"] == 400
    frame = pd.DataFrame([{"resolution_type": "auto", "priority": "normal"}])
    assert routing_metrics(frame, [result])["unconfirmed_or_failed"] == 1


def test_failed_faq_jobs_count_once_and_l2_draft_failures_do_not():
    results: list[dict[str, object]] = [
        {"decision": "l2", "job_status": "failed", "first_blocking_gate": "verification_failed"},
        {
            "decision": "l2",
            "initial_decision": "auto",
            "job_status": "rejected",
            "first_blocking_gate": "verification_rejected",
        },
        {"decision": "l2", "job_status": "failed", "first_blocking_gate": "complex"},
        {
            "decision": "l2",
            "initial_decision": "auto",
            "job_status": "cancelled",
            "first_blocking_gate": "manual_route",
        },
        {"decision": "l2"},
    ]
    rows = pd.DataFrame([{"resolution_type": "l2", "priority": "normal"}] * len(results))
    metrics = routing_metrics(rows, results)
    assert metrics["unconfirmed_or_failed"] == 2 and metrics["containment"]["rate"] == 0
    assert metrics["cancelled_before_delivery"] == 1
