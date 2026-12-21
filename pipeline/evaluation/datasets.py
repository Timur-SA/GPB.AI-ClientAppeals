"""Загрузка датасетов кейса в едином виде.

Все эксперименты работают с одним контрактом: колонка ``text`` с исходным
текстом, колонка ``norm_text`` с шаблоном после нормализации PII, колонки
целевых меток и гарантированно уникальный ``request_id``.

Файлы датасета поставляются в двух вариантах — с повторами (``*_full``) и
очищенные (``*_unique``). Для обучения и оценки используются только очищенные:
в исходных 1806 размеченных строк всего 41 уникальный шаблон, и повторы дают
ложное ощущение объёма.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .integrity import validate_dataset
from .text import normalize_text

PROJECT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = PROJECT_DIR / "data"

TARGETS: tuple[str, ...] = ("category", "subcategory", "complexity", "priority")

#: Колонка группировки: текст после нормализации PII, то есть шаблон.
GROUP_COLUMN = "norm_text"

# Очищенный исходный датасет: 844 уникальных размеченных текста, 41 шаблон.
ORIGINAL_LABELLED = "Bank_support_cleaned.csv"
# Сырая выгрузка: 2000 строк, из них 1806 размеченных.
ORIGINAL_RAW = "bank_support_dataset.csv"
SYNTHETIC_TRAIN = "synthetic_train.csv"
SYNTHETIC_TEST = "synthetic_test.csv"
HOLDOUT_TRAIN = "template_train_unique.csv"
HOLDOUT_VAL = "template_val_unique.csv"
HOLDOUT_TEST = "template_test_unique.csv"


def _prepare(frame: pd.DataFrame, *, name: str, id_prefix: str) -> pd.DataFrame:
    """Приводит прочитанный датасет к общему контракту."""
    required = ("text", *TARGETS)
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(f"{name}: нет колонок {missing}")

    frame = frame.dropna(subset=list(required)).copy()
    frame = frame[frame["text"].astype(str).str.strip() != ""].copy()
    if frame.empty:
        raise ValueError(f"{name}: не осталось размеченных строк")

    if "request_id" not in frame.columns or frame["request_id"].isna().any():
        frame["request_id"] = [f"{id_prefix}-{index:04d}" for index in range(len(frame))]
    frame["request_id"] = frame["request_id"].astype(str)

    if frame["request_id"].duplicated().any():
        raise ValueError(f"{name}: повторяющиеся request_id")

    for target in TARGETS:
        frame[target] = frame[target].astype(str)

    frame["text"] = frame["text"].astype(str)
    frame["norm_text"] = frame["text"].map(normalize_text)
    return frame.reset_index(drop=True)


def load_frame(path: Path, *, id_prefix: str = "REQ") -> pd.DataFrame:
    """Читает датасет и приводит его к общему контракту.

    Строки без целевых меток отбрасываются: метрики считаются только на
    размеченной части. Если ``request_id`` отсутствует, он синтезируется с
    указанным префиксом, чтобы предсказания можно было сопоставить с данными.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Нет файла датасета: {path}")

    return _prepare(pd.read_csv(path), name=path.name, id_prefix=id_prefix)


def load_original_labelled(data_dir: Path = DEFAULT_DATA_DIR) -> pd.DataFrame:
    """Очищенная размеченная часть исходного датасета (844 строки, 41 шаблон)."""
    validate_dataset(Path(data_dir) / ORIGINAL_RAW)
    return load_frame(Path(data_dir) / ORIGINAL_LABELLED, id_prefix="REQ")


def load_original_raw(data_dir: Path = DEFAULT_DATA_DIR) -> pd.DataFrame:
    """Размеченная часть сырой выгрузки: 1806 строк, дубли по тексту сохранены.

    Нужна только для презентационных замеров: строки одного шаблона здесь
    повторяются столько раз, сколько их было в исходном файле, поэтому метрика
    взвешивается по частоте копий.
    """
    path = Path(data_dir) / ORIGINAL_RAW
    if not path.exists():
        raise FileNotFoundError(f"Нет файла датасета: {path}")

    validate_dataset(path)
    frame = pd.read_csv(path)
    if "label_source" in frame.columns:
        frame = frame[frame["label_source"].astype(str) == "human"].copy()

    return _prepare(frame, name=path.name, id_prefix="REQ")


def load_synthetic_train(data_dir: Path = DEFAULT_DATA_DIR) -> pd.DataFrame:
    """Сгенерированные обращения для обучения (359 уникальных текстов)."""
    return load_frame(Path(data_dir) / SYNTHETIC_TRAIN, id_prefix="SYN")


def load_synthetic_test(data_dir: Path = DEFAULT_DATA_DIR) -> pd.DataFrame:
    """Отложенный синтетический набор для проверки обобщения на новые формулировки."""
    return load_frame(Path(data_dir) / SYNTHETIC_TEST, id_prefix="SYN")


def dedupe_templates(frame: pd.DataFrame, *, label: str | None = None) -> pd.DataFrame:
    """Оставляет по одному представителю каждого текстового шаблона.

    Строки одного шаблона отличаются только масками PII: новой информации они
    не несут, но искажают веса — шаблон с 84 копиями перевешивает шаблон с
    одной. Используется и при обучении, и для замера на уровне шаблонов.

    Если передан ``label``, проверяется, что у шаблона одно значение метки:
    иначе дедупликация скрыла бы конфликт разметки.
    """
    if frame.empty:
        return frame.reset_index(drop=True)

    if label is not None:
        spread = frame.groupby(GROUP_COLUMN)[label].nunique()
        conflicting = spread[spread > 1]
        if not conflicting.empty:
            raise ValueError(
                f"У {len(conflicting)} шаблонов разные значения «{label}»: "
                f"{list(conflicting.index[:3])}"
            )

    return frame.loc[~frame[GROUP_COLUMN].duplicated()].reset_index(drop=True)
