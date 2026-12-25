"""Проверки протокола оценки: разбиение без утечки и расчёт метрик."""

from __future__ import annotations

import pandas as pd
import pytest
from pipeline.evaluation import (
    TARGETS,
    confusion_table,
    dedupe_templates,
    evaluate,
    expand_predictions,
    grouped_folds,
    load_holdout_split,
    load_original_labelled,
    load_original_raw,
    normalize_text,
    per_class_table,
    top_confusions,
)


@pytest.fixture(scope="module")
def original() -> pd.DataFrame:
    return load_original_labelled()


@pytest.fixture(scope="module")
def raw() -> pd.DataFrame:
    return load_original_raw()


def test_clean_dataset_has_expected_shape(original: pd.DataFrame) -> None:
    assert len(original) == 844
    assert original["norm_text"].nunique() == 41
    assert original["request_id"].is_unique
    assert original[list(TARGETS)].notna().all().all()


def test_grouped_folds_do_not_leak_templates(original: pd.DataFrame) -> None:
    folds = grouped_folds(original, n_splits=5)

    assert len(folds) == 5
    covered: set[str] = set()

    for fold in folds:
        train_templates = set(fold.train["norm_text"])
        test_templates = set(fold.test["norm_text"])

        assert not train_templates & test_templates
        assert not covered & test_templates, "шаблон попал в два тестовых фолда"
        covered |= test_templates
        assert len(fold.train) + len(fold.test) == len(original)

    assert covered == set(original["norm_text"])


def test_grouped_folds_reject_too_many_splits(original: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="фолдов"):
        grouped_folds(original, n_splits=100)


def test_holdout_split_is_disjoint_and_complete() -> None:
    split = load_holdout_split()

    assert len(split.train) + len(split.val) + len(split.test) == 844
    assert not set(split.train["norm_text"]) & set(split.val["norm_text"])
    assert not set(split.train["norm_text"]) & set(split.test["norm_text"])
    assert not set(split.val["norm_text"]) & set(split.test["norm_text"])
    assert len(split.holdout) == len(split.val) + len(split.test)


def test_evaluate_perfect_predictions() -> None:
    y = pd.Series(["a", "b", "b", "c"])
    metrics = evaluate(y, y.to_numpy())

    assert metrics["accuracy"] == pytest.approx(1.0)
    assert metrics["macro_f1"] == pytest.approx(1.0)
    assert metrics["n"] == 4


def test_evaluate_macro_f1_penalizes_rare_class() -> None:
    y_true = pd.Series(["major"] * 9 + ["rare"])
    y_pred = pd.Series(["major"] * 10)

    metrics = evaluate(y_true, y_pred)

    assert metrics["accuracy"] == pytest.approx(0.9)
    assert metrics["macro_f1"] == pytest.approx(0.4737, abs=1e-3)


def test_evaluate_rejects_length_mismatch() -> None:
    with pytest.raises(ValueError, match="Разная длина"):
        evaluate(pd.Series(["a", "b"]), pd.Series(["a"]).to_numpy())


def test_per_class_table_and_confusion() -> None:
    y_true = pd.Series(["a", "a", "b", "b"])
    y_pred = pd.Series(["a", "b", "b", "b"]).to_numpy()

    table = per_class_table(y_true, y_pred)
    assert table.loc["b", "precision"] == pytest.approx(0.667, abs=1e-3)
    assert table.loc["a", "support"] == 2

    matrix = confusion_table(y_true, y_pred)
    assert matrix.loc["a", "b"] == 1
    assert matrix.loc["b", "b"] == 2

    pairs = top_confusions(y_true, y_pred)
    assert list(pairs.columns) == ["true", "pred", "count"]
    assert pairs.iloc[0].to_dict() == {"true": "a", "pred": "b", "count": 1}


def test_normalize_text_collapses_pii() -> None:
    first = "Карта **** 1234, списали 1 500 ₽ 10.05.2026"
    second = "Карта **** 9876, списали 87 000 ₽ 11.06.2026"

    assert normalize_text(first) == normalize_text(second)
    assert "<card>" in normalize_text(first)
    assert "<sum>" in normalize_text(first)


def test_normalize_text_folds_yo_and_nfkc() -> None:
    assert normalize_text("Где взять выписку по счёту?") == normalize_text(
        "Где взять выписку по счету?"
    )
    assert normalize_text("Платёж №1") == normalize_text("ПЛАТЕЖ №1")


def test_dedupe_templates_keeps_single_representative(original: pd.DataFrame) -> None:
    deduped = dedupe_templates(original, label="category")

    assert len(deduped) == original["norm_text"].nunique()
    assert deduped["norm_text"].is_unique
    assert set(deduped["category"]) == set(original["category"])


def test_dedupe_templates_rejects_conflicting_labels() -> None:
    frame = pd.DataFrame(
        {
            "norm_text": ["t", "t", "other"],
            "category": ["cards", "credits", "cards"],
        }
    )

    with pytest.raises(ValueError, match="разные значения"):
        dedupe_templates(frame, label="category")


def test_dedupe_templates_is_noop_without_label() -> None:
    frame = pd.DataFrame({"norm_text": ["t", "t", "other"], "category": ["a", "b", "a"]})

    assert len(dedupe_templates(frame)) == 2


def test_raw_dataset_expands_from_templates(original: pd.DataFrame, raw: pd.DataFrame) -> None:
    assert len(raw) == 1805
    assert set(raw["norm_text"]) == set(original["norm_text"])

    predictions = original[["norm_text", "category"]].rename(columns={"category": "pred"})
    predictions["confidence"] = 1.0

    expanded = expand_predictions(predictions, raw)

    assert len(expanded) == len(raw)
    assert expanded["pred"].notna().all()
    by_template = expanded.groupby("norm_text")["pred"].nunique()
    assert (by_template == 1).all()


def test_expand_predictions_rejects_uncovered_template(raw: pd.DataFrame) -> None:
    predictions = pd.DataFrame(
        {"norm_text": ["только этот шаблон"], "pred": ["x"], "confidence": [1.0]}
    )

    with pytest.raises(ValueError, match="без предсказаний"):
        expand_predictions(predictions, raw)


def test_expand_predictions_rejects_conflicting_predictions(
    original: pd.DataFrame, raw: pd.DataFrame
) -> None:
    template = original["norm_text"].iloc[0]
    predictions = original[["norm_text"]].copy()
    predictions["pred"] = "x"
    predictions.loc[0, "norm_text"] = template
    predictions.loc[1, "norm_text"] = template
    predictions.loc[1, "pred"] = "y"
    predictions["confidence"] = 1.0

    with pytest.raises(ValueError, match="разные предсказания"):
        expand_predictions(predictions, raw)
