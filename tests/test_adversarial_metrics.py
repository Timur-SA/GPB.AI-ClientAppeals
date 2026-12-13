from pipeline.evaluation.adversarial import action_metrics, label_accuracy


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
