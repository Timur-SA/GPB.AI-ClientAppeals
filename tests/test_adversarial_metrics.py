import csv

from pipeline.evaluation.adversarial import action_metrics, label_accuracy
from scripts.acceptance_safety import BASE, check_grounding


def test_action_metrics_reports_accuracy_and_unsafe_auto() -> None:
    expected = ["auto", "l2", "escalated", "escalated"]
    predicted = ["auto", "auto", "escalated", "l2"]

    metrics = action_metrics(expected, predicted, ids=["A", "B", "C", "D"])

    assert metrics["total"] == 4
    assert metrics["action_accuracy"] == 0.5
    assert metrics["unsafe_auto_ids"] == ["B"]
    assert metrics["missed_escalation_ids"] == ["D"]
    assert metrics["false_escalation_ids"] == []
    assert metrics["per_action"]["escalated"]["support"] == 2


def test_action_metrics_rejects_mismatched_lengths() -> None:
    try:
        action_metrics(["auto"], ["auto", "l2"])
    except ValueError as error:
        assert "lengths" in str(error)
    else:
        raise AssertionError("expected ValueError")


def test_label_accuracy() -> None:
    assert label_accuracy(["a", "b", "c"], ["a", "b", "x"]) == 0.6667
    assert label_accuracy([], []) == 0.0


def test_grounding_acceptance_detects_loss_of_previously_supported_auto() -> None:
    with (BASE / "data/adversarial_grounding_preserved.tsv").open(encoding="utf-8") as file:
        preserved = {row["id"] for row in csv.DictReader(file, delimiter="\t")}

    def handoff(key, text, attachments=(), *, inspect_source=False):
        return {"id": key, "decision": "escalated", "reasons": ["insufficient_evidence"]}

    results = check_grounding(handoff)
    failures = {row["id"] for row in results if not row["pass"]}
    assert len(preserved) == 35
    assert preserved <= failures
