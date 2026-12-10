"""Единый протокол оценки классификатора обращений.

Пакет фиксирует, чтобы эксперименты и пайплайны мерились одинаково:

* ``datasets`` — как читать датасеты (только очищенные, с ``norm_text``);
* ``splits`` — как делить без утечки шаблонов (GroupKFold или фиксированный
  holdout проекта);
* ``metrics`` — как считать macro-F1 и разбор ошибок по классам;
* ``presentation`` — как развернуть предсказания шаблонов на строки выгрузки.

Два режима замера, и это главное соглашение:

* **core** (по умолчанию) — метрики только на уникальных шаблонах. Строки
  одного шаблона отличаются лишь масками PII, поэтому не добавляют
  информации, а только искажают веса. Это режим для сравнения моделей.
* **presentation** — дополнительно метрики на очищенной выгрузке (844 строки)
  и на сырой (1805 строк). Числа взвешены по частоте копий: годятся для
  отчёта и демо, но не для выбора модели — доверительный интервал на них
  фиктивно узкий, потому что это те же предсказания шаблонов.

Пример:

    from pipeline.evaluation import evaluate, grouped_folds, load_original_labelled

    frame = load_original_labelled()
    for fold in grouped_folds(frame, n_splits=5):
        model.fit(fold.train["norm_text"], fold.train["category"])
        ...
"""

from .datasets import (
    DEFAULT_DATA_DIR,
    GROUP_COLUMN,
    TARGETS,
    dedupe_templates,
    load_frame,
    load_original_labelled,
    load_original_raw,
    load_synthetic_test,
    load_synthetic_train,
)
from .metrics import (
    Metrics,
    confusion_table,
    evaluate,
    per_class_table,
    top_confusions,
)
from .presentation import expand_predictions
from .splits import (
    DEFAULT_FOLDS,
    Fold,
    HoldoutSplit,
    grouped_folds,
    load_holdout_split,
)
from .text import normalize_text

__all__ = [
    "DEFAULT_DATA_DIR",
    "DEFAULT_FOLDS",
    "GROUP_COLUMN",
    "Fold",
    "HoldoutSplit",
    "Metrics",
    "TARGETS",
    "confusion_table",
    "dedupe_templates",
    "evaluate",
    "expand_predictions",
    "grouped_folds",
    "load_frame",
    "load_holdout_split",
    "load_original_labelled",
    "load_original_raw",
    "load_synthetic_test",
    "load_synthetic_train",
    "normalize_text",
    "per_class_table",
    "top_confusions",
]
