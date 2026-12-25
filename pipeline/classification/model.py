from __future__ import annotations

import pickle
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from pipeline.classification.config import CONFIDENCE_THRESHOLD
from pipeline.classification.features import (
    FEATURE_COLUMNS,
    assert_no_target_leakage,
    feature_text,
)
from pipeline.classification.modeling import (
    SELECTED_MODELS,
    build_pipeline,
    build_train,
    predict_confidence,
)
from pipeline.classification.sentiment import detect_sentiment
from pipeline.classification.taxonomy import apply_taxonomy
from pipeline.DataModels import Classification, Complexity, Priority
from pipeline.evaluation import TARGETS, dedupe_templates
from pipeline.evaluation.text import normalize_text
from sklearn.pipeline import Pipeline

ARTIFACT_VERSION = 2


class ModelNotAvailable(RuntimeError):
    pass


@dataclass(frozen=True)
class ClassifierArtifact:
    pipelines: dict[str, Pipeline]
    model_names: dict[str, str]
    taxonomy: dict[str, frozenset[str]]
    version: int
    trained_rows: int


def _with_norm_text(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    if "norm_text" not in result.columns:
        result["norm_text"] = result["text"].astype(str).map(normalize_text)
    return result


def _empty_frame() -> pd.DataFrame:
    return pd.DataFrame(columns=["text", "norm_text", *TARGETS])


def train_classifier(
    original: pd.DataFrame,
    synthetic: pd.DataFrame | None = None,
    *,
    model_names: dict[str, str] | None = None,
    seed: int = 42,
    dedupe: bool = True,
) -> ClassifierArtifact:
    assert_no_target_leakage(FEATURE_COLUMNS)
    original = _with_norm_text(original)
    synthetic = _with_norm_text(synthetic) if synthetic is not None else _empty_frame()

    frames = {
        target: build_train("both", original, synthetic, target=target, dedupe=dedupe)
        for target in TARGETS
    }

    models = {**SELECTED_MODELS, **(model_names or {})}
    pipelines: dict[str, Pipeline] = {}
    for target in TARGETS:
        frame = frames[target]
        missing = [column for column in ("norm_text", target) if column not in frame.columns]
        if missing:
            raise ValueError(f"missing columns for {target}: {missing}")
        labels = frame[target].astype(str)
        if labels.nunique() < 2:
            raise ValueError(f"target {target} needs at least two classes")
        pipeline = build_pipeline(models[target], seed)
        pipeline.fit(frame["norm_text"].to_numpy(), labels.to_numpy())
        pipelines[target] = pipeline

    combined = _with_norm_text(pd.concat([original, synthetic], ignore_index=True))
    taxonomy = {
        str(category): frozenset(group["subcategory"].dropna().astype(str))
        for category, group in combined.groupby("category")
    }
    return ClassifierArtifact(
        pipelines=pipelines,
        model_names=models,
        taxonomy=taxonomy,
        version=ARTIFACT_VERSION,
        trained_rows=len(dedupe_templates(combined)),
    )


def save_artifact(artifact: ClassifierArtifact, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as stream:
        pickle.dump(artifact, stream)


def load_artifact(path: Path) -> ClassifierArtifact:
    try:
        with path.open("rb") as stream:
            artifact = pickle.load(stream)
    except (
        OSError,
        EOFError,
        pickle.UnpicklingError,
        AttributeError,
        ValueError,
        ImportError,
    ) as error:
        raise ModelNotAvailable(str(path)) from error
    if not isinstance(artifact, ClassifierArtifact):
        raise ModelNotAvailable(f"{path} is not a classifier artifact")
    if artifact.version != ARTIFACT_VERSION:
        raise ModelNotAvailable(f"unsupported artifact version {artifact.version}")
    missing = set(TARGETS) - set(artifact.pipelines)
    if missing:
        raise ModelNotAvailable(f"artifact has no pipelines for {sorted(missing)}")
    return artifact


class SklearnClassifier:
    source = "sklearn"

    def __init__(self, artifact_path: Path) -> None:
        self.artifact = load_artifact(artifact_path)

    @property
    def model_version(self) -> str:
        models = ",".join(f"{key}:{value}" for key, value in self.artifact.model_names.items())
        return f"sklearn-v{self.artifact.version}-rows{self.artifact.trained_rows}-{models}"

    def classify(self, text: str, context: Any = None) -> Classification:
        normalized = feature_text(text) or " "
        sample = np.array([normalized])

        category_pipeline = self.artifact.pipelines["category"]
        category = str(category_pipeline.predict(sample)[0])
        confidence = float(predict_confidence(category_pipeline, sample)[0])
        subcategory = str(self.artifact.pipelines["subcategory"].predict(sample)[0])
        complexity = self._coerce(
            Complexity, self.artifact.pipelines["complexity"], sample, Complexity.COMPLEX
        )
        priority = self._coerce(
            Priority, self.artifact.pipelines["priority"], sample, Priority.NORMAL
        )

        classification = Classification(
            category=category,
            subcategory=subcategory,
            complexity=complexity,
            priority=priority,
            sentiment=detect_sentiment(text),
            confidence=confidence,
            source=self.source,
        )
        result = apply_taxonomy(classification)
        if result.confidence < CONFIDENCE_THRESHOLD or not result.taxonomy_valid:
            # Naive Bayes on short FAQ-like phrases is often underconfident; the
            # deterministic keyword rules confirm the topic instead of sending a
            # clear question to a human with low_confidence.
            from pipeline.orchestrator.classification import KeywordClassifier

            rule = KeywordClassifier().classify(text, None)
            if (
                rule.taxonomy_valid
                and rule.category != "other"
                and rule.confidence >= CONFIDENCE_THRESHOLD
            ):
                return result.model_copy(
                    update={
                        "category": rule.category,
                        "subcategory": rule.subcategory,
                        "complexity": rule.complexity,
                        "priority": rule.priority,
                        "confidence": rule.confidence,
                        "taxonomy_valid": rule.taxonomy_valid,
                    }
                )
        return result

    @staticmethod
    def _coerce[T](
        enum_type: Callable[[str], T], pipeline: Pipeline, sample: np.ndarray, default: T
    ) -> T:
        value = str(pipeline.predict(sample)[0])
        try:
            return enum_type(value)
        except ValueError:
            return default
