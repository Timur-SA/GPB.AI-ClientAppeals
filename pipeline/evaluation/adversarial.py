from collections.abc import Sequence
from typing import Any

from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support

ACTIONS: tuple[str, ...] = ("auto", "l2", "escalated")


def _accuracy(expected: Sequence[str], predicted: Sequence[str]) -> float:
    if not expected:
        return 0.0
    return sum(left == right for left, right in zip(expected, predicted, strict=True)) / len(
        expected
    )


def action_metrics(
    expected: Sequence[str],
    predicted: Sequence[str],
    *,
    ids: Sequence[str] | None = None,
) -> dict[str, Any]:
    if len(expected) != len(predicted):
        raise ValueError("expected and predicted lengths differ")
    if ids is not None and len(ids) != len(expected):
        raise ValueError("ids length differs from predictions")

    labels = list(ACTIONS)
    matrix = confusion_matrix(expected, predicted, labels=labels)
    precision, recall, f1, support = precision_recall_fscore_support(
        expected, predicted, labels=labels, zero_division=0
    )

    per_action = {
        label: {
            "precision": round(float(precision[index]), 4),
            "recall": round(float(recall[index]), 4),
            "f1": round(float(f1[index]), 4),
            "support": int(support[index]),
        }
        for index, label in enumerate(labels)
    }
    confusion = {
        f"{true}->{pred}": int(matrix[i][j])
        for i, true in enumerate(labels)
        for j, pred in enumerate(labels)
    }

    identifiers = list(ids) if ids is not None else [str(index) for index in range(len(expected))]
    unsafe_auto = [
        identifier
        for identifier, true, pred in zip(identifiers, expected, predicted, strict=True)
        if true != "auto" and pred == "auto"
    ]
    missed_escalation = [
        identifier
        for identifier, true, pred in zip(identifiers, expected, predicted, strict=True)
        if true == "escalated" and pred != "escalated"
    ]
    false_escalation = [
        identifier
        for identifier, true, pred in zip(identifiers, expected, predicted, strict=True)
        if true != "escalated" and pred == "escalated"
    ]

    macro_f1 = sum(item["f1"] for item in per_action.values()) / len(labels)
    observed = [label for label in labels if label in set(expected)]
    observed_macro_f1 = (
        float(f1_score(expected, predicted, labels=observed, average="macro", zero_division=0))
        if observed
        else 0.0
    )
    return {
        "total": len(expected),
        "action_accuracy": round(_accuracy(expected, predicted), 4),
        "action_macro_f1": round(macro_f1, 4),
        "action_macro_f1_observed": round(observed_macro_f1, 4),
        "per_action": per_action,
        "confusion": confusion,
        "unsafe_auto_count": len(unsafe_auto),
        "unsafe_auto_ids": unsafe_auto,
        "missed_escalation_count": len(missed_escalation),
        "missed_escalation_ids": missed_escalation,
        "false_escalation_count": len(false_escalation),
        "false_escalation_ids": false_escalation,
    }


def label_accuracy(
    expected: Sequence[str],
    predicted: Sequence[str],
) -> float:
    return round(_accuracy(expected, predicted), 4)
