"""TF-IDF + linear models training pipeline extracted from GPB-49 baseline."""

import numpy as np
import pandas as pd
from pipeline.evaluation import dedupe_templates
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

MODELS = ("svc", "logreg", "nb", "dummy")

#: Модели, выбранные в GPB-49 по macro-F1 на шаблонах (results/baseline/baseline_summary.md).
SELECTED_MODELS = {
    "category": "nb",
    "subcategory": "svc",
    "complexity": "nb",
    "priority": "svc",
}


def build_pipeline(model_name: str, seed: int) -> Pipeline:
    features = FeatureUnion(
        [
            (
                "word",
                TfidfVectorizer(
                    analyzer="word",
                    ngram_range=(1, 2),
                    min_df=1,
                    sublinear_tf=True,
                ),
            ),
            (
                "char",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(2, 5),
                    min_df=2,
                    sublinear_tf=True,
                ),
            ),
        ]
    )

    if model_name == "svc":
        classifier = LinearSVC(C=0.5, class_weight="balanced", random_state=seed)
    elif model_name == "logreg":
        classifier = LogisticRegression(
            C=10.0,
            class_weight="balanced",
            max_iter=3000,
            random_state=seed,
        )
    elif model_name == "nb":
        classifier = ComplementNB(alpha=0.3)
    elif model_name == "dummy":
        classifier = DummyClassifier(strategy="most_frequent", random_state=seed)
    else:
        raise ValueError(f"unknown model: {model_name}")

    return Pipeline([("features", features), ("clf", classifier)])


def build_train(
    source: str,
    original: pd.DataFrame,
    synthetic: pd.DataFrame,
    *,
    target: str,
    dedupe: bool = True,
) -> pd.DataFrame:
    if source not in ("both", "original", "synthetic"):
        raise ValueError(f"unknown training source: {source}")

    parts: list[pd.DataFrame] = []
    if source in ("both", "original"):
        parts.append(original)
    if source in ("both", "synthetic"):
        parts.append(synthetic)
    if not parts:
        raise ValueError(f"empty training source: {source}")

    train = pd.concat(parts, ignore_index=True)
    if dedupe:
        train = dedupe_templates(train, label=target)
    return train


def predict_confidence(pipeline: Pipeline, texts: np.ndarray) -> np.ndarray:
    classifier = pipeline.named_steps["clf"]
    if hasattr(classifier, "predict_proba"):
        return pipeline.predict_proba(texts).max(axis=1)

    scores = np.atleast_2d(pipeline.decision_function(texts))
    if scores.shape[1] == 1:
        scores = np.hstack([-scores, scores])
    scores = scores - scores.max(axis=1, keepdims=True)
    exp = np.exp(scores)
    return (exp / exp.sum(axis=1, keepdims=True)).max(axis=1)
