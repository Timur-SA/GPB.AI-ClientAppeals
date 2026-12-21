"""Схемы разбиения датасета без утечки текстовых шаблонов.

В датасете 1806 размеченных строк, но всего 41 уникальный шаблон: тексты
различаются только масками PII. Случайное разбиение по строкам помещает один
и тот же шаблон и в обучение, и в проверку, поэтому метрики становятся
фиктивными. Все схемы здесь группируют строки по ``norm_text`` и переносят
шаблон целиком в одну часть.

Два протокола:

* ``grouped_folds`` — кросс-валидация по всем 41 шаблону. Каждый шаблон
  побывает в тесте, оценка идёт на всех строках и всех классах; это основной
  протокол для сравнения моделей.
* ``load_holdout_split`` — фиксированное разбиение проекта (GPB-78) на
  train/val/test. Нужно как контрольное число на неизменной отложенной части.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from sklearn.model_selection import GroupKFold

from .datasets import (
    DEFAULT_DATA_DIR,
    GROUP_COLUMN,
    HOLDOUT_TEST,
    HOLDOUT_TRAIN,
    HOLDOUT_VAL,
    ORIGINAL_RAW,
    load_frame,
)
from .integrity import validate_dataset

DEFAULT_FOLDS = 5


@dataclass(frozen=True)
class Fold:
    """Одна итерация кросс-валидации: обучение и проверка без общих шаблонов."""

    name: str
    train: pd.DataFrame
    test: pd.DataFrame


@dataclass(frozen=True)
class HoldoutSplit:
    """Фиксированное разбиение проекта: обучение, валидация, тест."""

    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame

    @property
    def holdout(self) -> pd.DataFrame:
        """Валидация и тест вместе: покрывают 7 категорий из 10 вместо 5 и 4."""
        return pd.concat([self.val, self.test], ignore_index=True)


def _check_disjoint(left: pd.DataFrame, right: pd.DataFrame, name: str) -> None:
    overlap = set(left[GROUP_COLUMN]) & set(right[GROUP_COLUMN])
    if overlap:
        raise ValueError(
            f"{name}: {len(overlap)} общих шаблонов, разбиение с утечкой — {sorted(overlap)[:3]}"
        )


def grouped_folds(
    frame: pd.DataFrame,
    *,
    n_splits: int = DEFAULT_FOLDS,
    group_column: str = GROUP_COLUMN,
) -> list[Fold]:
    """GroupKFold по текстовым шаблонам.

    Шаблон целиком попадает либо в обучение, либо в проверку. Внутри каждой
    итерации проверяется, что пересечения нет: если разбиение поменяется,
    ошибка будет видна сразу, а не в виде завышенной метрики.
    """
    if n_splits < 2:
        raise ValueError("n_splits должно быть не меньше 2")
    if frame.empty:
        raise ValueError("Пустой датасет")
    if group_column not in frame.columns:
        raise ValueError(f"Нет колонки группировки: {group_column}")

    groups = frame[group_column]
    if groups.nunique() < n_splits:
        raise ValueError(
            f"Шаблонов {groups.nunique()}, а фолдов {n_splits}: часть фолдов будет пустой"
        )

    splitter = GroupKFold(n_splits=n_splits)
    folds: list[Fold] = []
    for index, (train_index, test_index) in enumerate(
        splitter.split(frame, groups=groups), start=1
    ):
        train = frame.iloc[train_index].reset_index(drop=True)
        test = frame.iloc[test_index].reset_index(drop=True)
        _check_disjoint(train, test, f"fold_{index}")
        folds.append(Fold(name=f"fold_{index}", train=train, test=test))
    return folds


def load_holdout_split(data_dir: Path = DEFAULT_DATA_DIR) -> HoldoutSplit:
    """Читает фиксированное разбиение и проверяет, что оно без утечки."""
    data_dir = Path(data_dir)
    validate_dataset(data_dir / ORIGINAL_RAW)
    split = HoldoutSplit(
        train=load_frame(data_dir / HOLDOUT_TRAIN, id_prefix="REQ"),
        val=load_frame(data_dir / HOLDOUT_VAL, id_prefix="REQ"),
        test=load_frame(data_dir / HOLDOUT_TEST, id_prefix="REQ"),
    )
    _check_disjoint(split.train, split.val, "train/val")
    _check_disjoint(split.train, split.test, "train/test")
    _check_disjoint(split.val, split.test, "val/test")
    return split
