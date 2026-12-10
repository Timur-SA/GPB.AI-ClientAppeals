"""Метрики классификации обращений.

Основная метрика — macro-F1: классы несбалансированы (FAQ и карты доминируют),
и общая accuracy скрывает провал на редких критичных классах вроде
``fraud_security``.

Все функции принимают истинные и предсказанные метки и не зависят от модели,
поэтому пригодны и для бейзлайна, и для агента, и для LLM-разметки.
"""

from __future__ import annotations

from typing import TypedDict

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

Labels = pd.Series | np.ndarray


class Metrics(TypedDict):
    n: int
    accuracy: float
    macro_precision: float
    macro_recall: float
    macro_f1: float
    weighted_f1: float


def _resolve_labels(values: Labels, labels: list[str] | None) -> list[str]:
    resolved = sorted(set(labels)) if labels is not None else sorted(set(values))
    if not resolved:
        raise ValueError("Нет меток для расчёта метрик")
    return resolved


def _validate(y_true: Labels, y_pred: Labels) -> None:
    if len(y_true) != len(y_pred):
        raise ValueError(f"Разная длина: истина {len(y_true)}, предсказание {len(y_pred)}")
    if len(y_true) == 0:
        raise ValueError("Пустая выборка")


def evaluate(y_true: Labels, y_pred: Labels, *, labels: list[str] | None = None) -> Metrics:
    """Считает accuracy и macro/weighted метрики.

    ``labels`` по умолчанию — классы, встречающиеся в ``y_true``: macro-F1
    усредняется по классам оцениваемой выборки, а не по всей таксономии.
    """
    _validate(y_true, y_pred)
    resolved = _resolve_labels(y_true, labels)
    return {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(
            precision_score(y_true, y_pred, labels=resolved, average="macro", zero_division=0)
        ),
        "macro_recall": float(
            recall_score(y_true, y_pred, labels=resolved, average="macro", zero_division=0)
        ),
        "macro_f1": float(
            f1_score(y_true, y_pred, labels=resolved, average="macro", zero_division=0)
        ),
        "weighted_f1": float(
            f1_score(y_true, y_pred, labels=resolved, average="weighted", zero_division=0)
        ),
    }


def per_class_table(
    y_true: Labels,
    y_pred: Labels,
    *,
    labels: list[str] | None = None,
) -> pd.DataFrame:
    """Precision, recall, F1 и support по каждому классу.

    Возвращает полный отчёт sklearn, включая строки ``accuracy`` и средних
    значений: так файл отчёта читается без дополнительных вычислений.
    """
    _validate(y_true, y_pred)
    resolved = _resolve_labels(y_true, labels)
    report = classification_report(
        y_true,
        y_pred,
        labels=resolved,
        output_dict=True,
        zero_division=0,
    )
    table = pd.DataFrame(report).T
    table.index.name = "class"
    return table


def confusion_table(
    y_true: Labels,
    y_pred: Labels,
    *,
    labels: list[str] | None = None,
) -> pd.DataFrame:
    """Матрица ошибок.

    По умолчанию включает и классы, которые модель предсказала, но которых нет
    в выборке: иначе «изобретённые» классы не видно в матрице.
    """
    _validate(y_true, y_pred)
    resolved = sorted(set(labels)) if labels is not None else sorted(set(y_true) | set(y_pred))
    matrix = confusion_matrix(y_true, y_pred, labels=resolved)
    return pd.DataFrame(matrix, index=resolved, columns=resolved)


def top_confusions(
    y_true: Labels,
    y_pred: Labels,
    *,
    limit: int | None = None,
) -> pd.DataFrame:
    """Самые частые ошибки: сколько раз класс X был предсказан как Y."""
    _validate(y_true, y_pred)
    pairs = pd.DataFrame({"true": list(y_true), "pred": list(y_pred)})
    pairs = pairs[pairs["true"] != pairs["pred"]]
    columns = ["true", "pred", "count"]
    if pairs.empty:
        return pd.DataFrame(columns=columns)

    counts = (
        pairs.value_counts(subset=["true", "pred"])
        .rename("count")
        .reset_index()
        .sort_values("count", ascending=False)
        .reset_index(drop=True)
    )
    return counts.head(limit) if limit is not None else counts
