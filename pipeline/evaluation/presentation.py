"""Замеры для презентации: метрики на строках, а не на шаблонах.

Основная оценка идёт по шаблонам: строки одного шаблона отличаются только
масками PII, поэтому не добавляют информации. Но для отчёта и демо нужно
показать качество на выгрузке целиком — там копии шаблонов взвешивают метрику
по частоте.

Предсказания всегда берутся out-of-fold: модель не видела шаблон, строки
которого размечаются. Расширение идёт по ``norm_text``, поэтому строка не
может получить прогноз чужого шаблона.
"""

from __future__ import annotations

import pandas as pd

from .datasets import GROUP_COLUMN


def expand_predictions(predictions: pd.DataFrame, frame: pd.DataFrame) -> pd.DataFrame:
    """Переносит предсказания шаблонов на все строки этих шаблонов.

    ``predictions`` — out-of-fold предсказания, где каждая строка несёт
    ``norm_text``, ``pred`` и ``confidence``. ``frame`` — выгрузка, на которой
    нужен замер (например, сырые 1805 строк). Возвращает строки ``frame`` с
    добавленными предсказаниями.

    Проверки: у шаблона одно предсказание, и каждый шаблон выгрузки покрыт
    обученной моделью. Иначе замер молча посчитался бы по неполным данным.
    """
    required = {GROUP_COLUMN, "pred", "confidence"}
    missing = required - set(predictions.columns)
    if missing:
        raise ValueError(f"В предсказаниях нет колонок: {sorted(missing)}")
    if GROUP_COLUMN not in frame.columns:
        raise ValueError(f"В выгрузке нет колонки {GROUP_COLUMN}")

    spread = predictions.groupby(GROUP_COLUMN)["pred"].nunique()
    conflicting = spread[spread > 1]
    if not conflicting.empty:
        raise ValueError(
            f"У {len(conflicting)} шаблонов разные предсказания: {list(conflicting.index[:3])}"
        )

    per_template = predictions.loc[
        ~predictions[GROUP_COLUMN].duplicated(),
        [GROUP_COLUMN, "pred", "confidence"],
    ]

    uncovered = set(frame[GROUP_COLUMN]) - set(per_template[GROUP_COLUMN])
    if uncovered:
        raise ValueError(
            f"{len(uncovered)} шаблонов выгрузки без предсказаний: {sorted(uncovered)[:3]}"
        )

    return frame.merge(
        per_template,
        on=GROUP_COLUMN,
        how="left",
        validate="many_to_one",
        sort=False,
    )
