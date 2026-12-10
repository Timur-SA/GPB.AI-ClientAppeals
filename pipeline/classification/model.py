from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
from pipeline.classification.features import (
    FEATURE_COLUMNS,
    assert_no_target_leakage,
    feature_text,
)
from pipeline.classification.sentiment import detect_sentiment
from pipeline.classification.taxonomy import apply_taxonomy
from pipeline.DataModels import Classification, Complexity, Priority
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

TARGETS: tuple[str, ...] = ("category", "subcategory", "complexity", "priority")
ARTIFACT_VERSION = 1


class ModelNotAvailable(RuntimeError):
    pass


@dataclass(frozen=True)
class ClassifierArtifact:
    vectorizer: TfidfVectorizer
    models: dict[str, LogisticRegression]
    taxonomy: dict[str, frozenset[str]]
    version: int
    trained_rows: int


def train_classifier(frame: pd.DataFrame, *, seed: int = 42) -> ClassifierArtifact:
    assert_no_target_leakage(FEATURE_COLUMNS)
    required = [*FEATURE_COLUMNS, *TARGETS]
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(f"missing columns: {missing}")

    data = frame.dropna(subset=list(TARGETS)).copy()
    data["text"] = data["text"].astype(str).map(feature_text)
    data = data[data["text"] != ""]
    if data.empty:
        raise ValueError("no labelled rows to train on")

    texts = data["text"].to_numpy()
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=1,
        max_features=50_000,
        sublinear_tf=True,
    )
    matrix = vectorizer.fit_transform(texts)

    models: dict[str, LogisticRegression] = {}
    for target in TARGETS:
        labels = data[target].astype(str)
        if labels.nunique() < 2:
            raise ValueError(f"target {target} needs at least two classes")
        model = LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=seed,
        )
        model.fit(matrix, labels)
        models[target] = model

    taxonomy = {
        str(category): frozenset(group["subcategory"].dropna().astype(str))
        for category, group in data.groupby("category")
    }
    return ClassifierArtifact(
        vectorizer=vectorizer,
        models=models,
        taxonomy=taxonomy,
        version=ARTIFACT_VERSION,
        trained_rows=len(data),
    )


def save_artifact(artifact: ClassifierArtifact, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as stream:
        pickle.dump(artifact, stream)


def load_artifact(path: Path) -> ClassifierArtifact:
    try:
        with path.open("rb") as stream:
            artifact = pickle.load(stream)
    except (OSError, EOFError, pickle.UnpicklingError, AttributeError) as error:
        raise ModelNotAvailable(str(path)) from error
    if not isinstance(artifact, ClassifierArtifact):
        raise ModelNotAvailable(f"{path} is not a classifier artifact")
    if artifact.version != ARTIFACT_VERSION:
        raise ModelNotAvailable(f"unsupported artifact version {artifact.version}")
    missing = set(TARGETS) - set(artifact.models)
    if missing:
        raise ModelNotAvailable(f"artifact has no models for {sorted(missing)}")
    return artifact


class SklearnClassifier:
    source = "sklearn"

    def __init__(self, artifact_path: Path) -> None:
        self.artifact = load_artifact(artifact_path)

    @property
    def model_version(self) -> str:
        return f"sklearn-v{self.artifact.version}-rows{self.artifact.trained_rows}"

    def classify(self, text: str, context: Any = None) -> Classification:
        normalized = feature_text(text) or " "
        matrix = self.artifact.vectorizer.transform([normalized])

        category, confidence = self._predict_with_confidence("category", matrix)
        subcategory = str(self.artifact.models["subcategory"].predict(matrix)[0])
        complexity = self._coerce(Complexity, self.artifact.models["complexity"], matrix, Complexity.COMPLEX)
        priority = self._coerce(Priority, self.artifact.models["priority"], matrix, Priority.NORMAL)

        classification = Classification(
            category=str(category),
            subcategory=subcategory,
            complexity=complexity,
            priority=priority,
            sentiment=detect_sentiment(text),
            confidence=confidence,
            source=self.source,
        )
        return apply_taxonomy(classification)

    def _predict_with_confidence(self, target: str, matrix: Any) -> tuple[str, float]:
        model = self.artifact.models[target]
        probabilities = model.predict_proba(matrix)[0]
        index = int(probabilities.argmax())
        return str(model.classes_[index]), float(probabilities[index])

    @staticmethod
    def _coerce[T](
        enum_type: type[T], model: LogisticRegression, matrix: Any, default: T
    ) -> T:
        value = str(model.predict(matrix)[0])
        try:
            return enum_type(value)  # type: ignore[call-arg]
        except ValueError:
            return default
