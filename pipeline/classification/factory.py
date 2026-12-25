import os
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pipeline.orchestrator.classification import Classifier


DEFAULT_ARTIFACT = os.environ.get("CLASSIFIER_ARTIFACT")


def default_classifier(artifact_path: Path | None = None) -> Classifier:
    raw_path = artifact_path or (Path(DEFAULT_ARTIFACT) if DEFAULT_ARTIFACT else None)
    if raw_path is None and (env_artifact := os.environ.get("CLASSIFIER_ARTIFACT")):
        raw_path = Path(env_artifact)
    if raw_path is None:
        from pipeline.orchestrator.classification import KeywordClassifier

        return KeywordClassifier()

    from pipeline.classification.model import ModelNotAvailable, SklearnClassifier

    try:
        return SklearnClassifier(raw_path)
    except ModelNotAvailable:
        from pipeline.orchestrator.classification import KeywordClassifier

        return KeywordClassifier()
