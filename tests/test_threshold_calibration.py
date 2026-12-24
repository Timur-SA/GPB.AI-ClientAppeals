from pathlib import Path

from pipeline.evaluation import load_holdout_split
from scripts import calibrate_thresholds


def test_grouped_val_split_is_template_disjoint() -> None:
    split = load_holdout_split()
    assert len(split.val) == 70
    assert split.val["norm_text"].nunique() == 6
    assert not set(split.val["norm_text"]) & set(split.train["norm_text"])
    assert not set(split.val["norm_text"]) & set(split.test["norm_text"])
    assert not set(split.train["norm_text"]) & set(split.test["norm_text"])


def test_percentile_handles_empty_and_bounds() -> None:
    assert calibrate_thresholds.percentile([], 0.5) is None
    assert calibrate_thresholds.percentile([10.0], 0.95) == 10.0
    assert calibrate_thresholds.percentile([0.0, 10.0], 0.5) == 5.0


def test_build_report_does_not_run_test_unless_requested(monkeypatch) -> None:
    split = load_holdout_split()
    calls: list[str] = []

    def fake_evaluate(dataset, threshold, artifact, *, safety_mode="rules_only"):
        calls.append("test" if len(dataset) == len(split.test) else "val")
        return {"threshold": threshold, "rows": len(dataset)}

    monkeypatch.setattr(calibrate_thresholds, "evaluate_threshold", fake_evaluate)
    report = calibrate_thresholds.build_report(
        Path("classifier.pkl"),
        (0.5,),
        final_threshold=0.5,
        include_final_test=False,
    )
    assert calls == ["val"]
    assert "final_test" not in report

    calls.clear()
    report_with_test = calibrate_thresholds.build_report(
        Path("classifier.pkl"),
        (0.5,),
        final_threshold=0.5,
        include_final_test=True,
    )
    assert calls == ["val", "test"]
    final_test = report_with_test["final_test"]
    assert isinstance(final_test, dict)
    assert final_test["threshold"] == 0.5
