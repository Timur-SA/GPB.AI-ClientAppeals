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
        frame, [{"decision": value} for value in ("auto", "auto", "escalated")]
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
