"""Обучение TF-IDF-классификатора границ для гибридного разбиения обращений.

Артефакт подключается через переменную окружения ``SPLITTER_ARTIFACT`` и
используется в ``pipeline.orchestrator.splitting.default_splitter``: явные
маркеры режутся правилами, остальные границы — моделью.

Запуск:
    PYTHONPATH=. python scripts/train_splitter.py
"""

from __future__ import annotations

import argparse
import pickle
import random
import sys
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from pipeline.orchestrator.splitting import (  # noqa: E402
    boundary_candidates,
    boundary_features,
)

DATA_DIR = PROJECT_DIR / "data"
DEFAULT_OUT = PROJECT_DIR / "artifacts" / "splitter.pkl"
SEED = 42
DATA_FILES = (
    "train.csv",
    "synthetic_train.csv",
    "template_train_unique.csv",
    "Bank_support_cleaned.csv",
)
JOIN_STYLES = (
    "sentence",
    "also",
    "krome",
    "zaodno",
    "eshche",
    "comma_a_eshche",
    "comma_takzhe",
    "comma_odnovremenno",
    "i",
)


def strip_greeting(text: str) -> str:
    import re

    cleaned = re.sub(
        r"^\s*(?:здравствуйте|добрый\s+(?:день|вечер|утро)|доброго\s+времени\s+суток|"
        r"привет(?:ствую)?)[\s!,.]*",
        "",
        text,
        count=1,
        flags=re.IGNORECASE,
    ).strip()
    return cleaned or text.strip()


def lower_first(text: str) -> str:
    return text[:1].lower() + text[1:] if text else text


def compose_pair(first: str, second: str, style: str) -> tuple[str, int]:
    a = strip_greeting(first).strip()
    b = strip_greeting(second).strip()
    a_body = a.rstrip(" .!?…")
    b_lower = lower_first(b)
    if style == "sentence":
        prefix = f"{a.rstrip()} "
        return f"{prefix}{b[:1].upper() + b[1:]}", len(prefix)
    if style == "also":
        prefix = f"{a.rstrip()} "
        return f"{prefix}Также {b_lower}", len(prefix)
    if style == "krome":
        prefix = f"{a.rstrip()} "
        return f"{prefix}Кроме того, {b_lower}", len(prefix)
    if style == "zaodno":
        prefix = f"{a.rstrip()} "
        return f"{prefix}Заодно {b_lower}", len(prefix)
    if style == "eshche":
        prefix = f"{a.rstrip()} "
        return f"{prefix}Ещё {b_lower}", len(prefix)
    if style == "comma_a_eshche":
        prefix = f"{a_body}, "
        return f"{prefix}а ещё {b_lower}", len(prefix)
    if style == "comma_takzhe":
        prefix = f"{a_body}, "
        return f"{prefix}также {b_lower}", len(prefix)
    if style == "comma_odnovremenno":
        prefix = f"{a_body}, "
        return f"{prefix}одновременно {b_lower}", len(prefix)
    prefix = f"{a_body} "
    return f"{prefix}и {b_lower}", len(prefix)


def single_intent_corpus() -> list[str]:
    frames = []
    for name in DATA_FILES:
        frame = pd.read_csv(DATA_DIR / name)
        frames.append(frame.loc[frame["subcategory"] != "multi_intent", ["text"]])
    corpus = pd.concat(frames, ignore_index=True)
    corpus["norm"] = corpus["text"].astype(str).str.casefold().str.strip()
    corpus = corpus.drop_duplicates("norm")
    return [" ".join(str(text).split()) for text in corpus["text"] if str(text).strip()]


def build_features(corpus: list[str], seed: int = SEED) -> pd.DataFrame:
    rng = random.Random(seed)
    rows: list[dict[str, object]] = []
    for text in corpus:
        for boundary in boundary_candidates(text):
            rows.append({"features": boundary_features(boundary), "label": 0})
    for _ in range(len(corpus) * 3):
        first, second = rng.sample(corpus, 2)
        style = rng.choice(JOIN_STYLES)
        composed, join_offset = compose_pair(first, second, style)
        candidates = boundary_candidates(composed)
        join = next((item for item in candidates if item.offset == join_offset), None)
        if join is None:
            continue
        for boundary in candidates:
            rows.append(
                {
                    "features": boundary_features(boundary),
                    "label": int(boundary is join),
                }
            )
    return pd.DataFrame(rows)


def build_pipeline(seed: int = SEED) -> Pipeline:
    features = FeatureUnion(
        [
            (
                "word",
                TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=1, sublinear_tf=True),
            ),
            (
                "char",
                TfidfVectorizer(
                    analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True
                ),
            ),
        ]
    )
    classifier = LinearSVC(C=0.5, class_weight="balanced", random_state=seed)
    return Pipeline([("features", features), ("clf", classifier)])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()

    corpus = single_intent_corpus()
    frame = build_features(corpus)
    pipeline = build_pipeline()
    pipeline.fit(frame["features"], frame["label"])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("wb") as stream:
        pickle.dump(
            {
                "pipeline": pipeline,
                "threshold": args.threshold,
                "version": 1,
                "trained_pairs": int(len(frame)),
            },
            stream,
        )
    print(
        f"Сохранено: {args.out}; шаблонов={len(corpus)}, границ={len(frame)}, "
        f"позитивов={int(frame['label'].sum())}"
    )


if __name__ == "__main__":
    main()
