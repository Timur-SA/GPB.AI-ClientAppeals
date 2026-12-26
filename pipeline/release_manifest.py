"""Pinned model, index and threshold manifest for the S5-02 release run."""

from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import pandas as pd
from pipeline.agent_intake.ml_safety import MANIFEST as SAFETY_MANIFEST
from pipeline.agent_intake.ml_safety import MANIFEST_SHA256
from pipeline.classification.config import CONFIDENCE_THRESHOLD
from pipeline.classification.model import ARTIFACT_VERSION
from pipeline.classification.modeling import SELECTED_MODELS
from pipeline.classification.support import SUPPORT, support_examples
from pipeline.classification.taxonomy import TAXONOMY_CONFIDENCE_CAP
from pipeline.evaluation import (
    TARGETS,
    dedupe_templates,
    load_holdout_split,
    load_synthetic_train,
)
from pipeline.orchestrator.splitting import DEFAULT_SPLITTER_THRESHOLD
from pipeline.retrieval.answerability import DEFAULT_HEAD, USER2_HEAD
from pipeline.retrieval.bge import BGEEncoder
from pipeline.retrieval.chunks import DEFAULT_SOURCE
from pipeline.retrieval.config import DEFAULT_MODEL, INDEX_PATHS
from pipeline.retrieval.dense import E5Encoder, User2Encoder
from pipeline.retrieval.faq_cache import DEFAULT_SIMILARITY_THRESHOLD
from pipeline.retrieval.handbook import CATALOG, indexed_chunks
from pipeline.retrieval.index import index_fingerprint, read_index_metadata
from pipeline.retrieval.reranker import EnglishRussianMiniLMReranker

ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = ROOT / "config" / "release_manifest.json"
SCHEMA = "gpb-s5-02-release-v1"
DOCUMENT_VERSION = "1.0"
ENCODER_CLASSES = {
    "bge": BGEEncoder,
    "user2": User2Encoder,
    "small": E5Encoder,
}


class ManifestMismatch(ValueError):
    """Checked-in release manifest differs from the current code or data."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _relative(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def _answerability_entry(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return {
        "path": _relative(path),
        "sha256": _sha256(path),
        "format_version": payload["format_version"],
        "encoder": payload["encoder"],
        "reranker": payload["reranker"],
        "threshold": payload["threshold"],
        "score_scale": payload["score_scale"],
    }


@lru_cache(maxsize=1)
def build_release_manifest() -> dict[str, Any]:
    """Compute the pinned manifest from code, checked-in data and config files."""
    chunks = indexed_chunks(DEFAULT_SOURCE)
    versions = sorted({chunk.version for chunk in chunks})
    if versions != [DOCUMENT_VERSION]:
        raise ManifestMismatch(f"Unexpected corpus versions: {versions}")

    split = load_holdout_split()
    synthetic = load_synthetic_train()
    trained_rows = len(
        dedupe_templates(pd.concat([split.train, synthetic, support_examples()], ignore_index=True))
    )
    model_names = {target: SELECTED_MODELS[target] for target in TARGETS}
    classifier_model_version = f"sklearn-v{ARTIFACT_VERSION}-rows{trained_rows}-" + ",".join(
        f"{target}:{model}" for target, model in model_names.items()
    )

    indexes: dict[str, Any] = {}
    for name in INDEX_PATHS:
        encoder = ENCODER_CLASSES[name]
        indexes[name] = {
            "path": INDEX_PATHS[name].as_posix(),
            "model_id": encoder.model_id,
            "revision": encoder.revision,
            "encoder": encoder.identity,
            "dimension": encoder.dimension,
            "index_fingerprint": index_fingerprint(chunks, encoder.identity),
        }

    reranker = EnglishRussianMiniLMReranker
    reranker_identity = f"{reranker.model_id}@{reranker.revision}"
    answerability = {
        "bge": _answerability_entry(DEFAULT_HEAD),
        "user2": _answerability_entry(USER2_HEAD),
    }
    for model, entry in answerability.items():
        if entry["encoder"] != indexes[model]["encoder"]:
            raise ManifestMismatch(f"Answerability encoder differs for {model}")
        if entry["reranker"] != reranker_identity:
            raise ManifestMismatch(f"Answerability reranker differs for {model}")

    safety = {
        "manifest_path": "pipeline/agent_intake/safety_manifest.json",
        "manifest_sha256": MANIFEST_SHA256,
        "schema": SAFETY_MANIFEST["schema"],
        "dataset_sha256": SAFETY_MANIFEST["dataset_sha256"],
        "models": {
            name: {
                "repo": model["repo"],
                "revision": model["revision"],
                "license": model["license"],
                "threat": model["threat"],
            }
            for name, model in SAFETY_MANIFEST["models"].items()
        },
        "thresholds": {
            "injection": SAFETY_MANIFEST["injection"]["threshold"],
            "toxicity": SAFETY_MANIFEST["toxicity"]["threshold"],
            "threat": SAFETY_MANIFEST["toxicity"]["threat_threshold"],
            "directed_insult": SAFETY_MANIFEST["toxicity"]["directed_insult_threshold"],
        },
    }

    baseline = json.loads((ROOT / "config" / "release_baseline.json").read_text(encoding="utf-8"))
    rules_baseline = json.loads(
        (ROOT / "config" / "release_baseline_rules_only.json").read_text(encoding="utf-8")
    )
    thresholds = {
        "classifier_confidence": CONFIDENCE_THRESHOLD,
        "taxonomy_confidence_cap": TAXONOMY_CONFIDENCE_CAP,
        "faq_cache_similarity": DEFAULT_SIMILARITY_THRESHOLD,
        "splitter_threshold": DEFAULT_SPLITTER_THRESHOLD,
        "answerability": {
            "bge": answerability["bge"]["threshold"],
            "user2": answerability["user2"]["threshold"],
        },
        "safety": dict(safety["thresholds"]),
        "release_baseline": {
            "golden_macro_f1": baseline["golden_macro_f1"],
            "adversarial_decision_accuracy": baseline["adversarial_decision_accuracy"],
            "rules_only_golden_macro_f1": rules_baseline["golden_macro_f1"],
            "rules_only_adversarial_decision_accuracy": (
                rules_baseline["adversarial_decision_accuracy"]
            ),
        },
    }

    return {
        "schema": SCHEMA,
        "ticket": "GPB-74",
        "task": "S5-02",
        "profile": {
            "agent_profile": "production",
            "safety_mode": "required",
            "retrieval_model": DEFAULT_MODEL,
            "grounding": True,
            "document_version": DOCUMENT_VERSION,
            "classifier": "sklearn",
        },
        "models": {
            "classifier": {
                "artifact_version": ARTIFACT_VERSION,
                "model_version": classifier_model_version,
                "trained_rows": trained_rows,
                "support_sha256": _sha256(SUPPORT),
                "model_names": model_names,
                "confidence_threshold": CONFIDENCE_THRESHOLD,
                "taxonomy_confidence_cap": TAXONOMY_CONFIDENCE_CAP,
            },
            "retrieval": {
                "default_model": DEFAULT_MODEL,
                "corpus": {
                    "path": _relative(DEFAULT_SOURCE),
                    "sha256": _sha256(DEFAULT_SOURCE),
                    "chunks": len(chunks),
                    "knowledge_sha256": _sha256(CATALOG),
                    "document_versions": versions,
                },
                "indexes": indexes,
            },
            "reranker": {
                "model_id": reranker.model_id,
                "revision": reranker.revision,
                "identity": reranker_identity,
            },
            "answerability": answerability,
            "safety": safety,
            "splitter": {
                "artifact_schema_version": 1,
                "threshold": DEFAULT_SPLITTER_THRESHOLD,
                "default_mode": "rules_only",
            },
        },
        "thresholds": thresholds,
    }


def load_release_manifest(path: Path = MANIFEST_PATH) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def verify_release_manifest(
    manifest: dict[str, Any] | None = None, path: Path = MANIFEST_PATH
) -> dict[str, Any]:
    expected = build_release_manifest()
    actual = manifest if manifest is not None else load_release_manifest(path)
    if actual != expected:
        differing = sorted(
            key for key in set(expected) | set(actual) if expected.get(key) != actual.get(key)
        )
        raise ManifestMismatch(
            "Release manifest is out of date in sections: " + ", ".join(differing)
        )
    return actual


def verify_runtime_artifacts(
    manifest: dict[str, Any],
    *,
    classifier_artifact: Path,
    retrieval_model: str,
    index_path: Path | None = None,
) -> dict[str, Any]:
    """Check local artifacts against the manifest and return their measured hashes."""
    if not classifier_artifact.is_file():
        raise ManifestMismatch(f"Classifier artifact not found: {classifier_artifact}")
    from pipeline.classification.model import load_artifact

    artifact = load_artifact(classifier_artifact)
    expected_classifier = manifest["models"]["classifier"]
    actual_names = {target: artifact.model_names[target] for target in TARGETS}
    if (
        artifact.version != expected_classifier["artifact_version"]
        or artifact.trained_rows != expected_classifier["trained_rows"]
        or actual_names != expected_classifier["model_names"]
    ):
        raise ManifestMismatch("Classifier artifact does not match the pinned manifest")

    retrieval = manifest["models"]["retrieval"]
    if retrieval_model not in retrieval["indexes"]:
        raise ManifestMismatch(f"Unsupported retrieval model: {retrieval_model}")
    expected_index = retrieval["indexes"][retrieval_model]
    resolved_index = index_path or (ROOT / expected_index["path"])
    if not resolved_index.is_file():
        raise ManifestMismatch(f"Retrieval index not found: {resolved_index}")
    metadata = read_index_metadata(resolved_index)
    if (
        metadata["fingerprint"] != expected_index["index_fingerprint"]
        or metadata["dimension"] != expected_index["dimension"]
        or metadata["rows"] != retrieval["corpus"]["chunks"]
    ):
        raise ManifestMismatch(f"Retrieval index {resolved_index} does not match the manifest")

    answerability_key = "user2" if retrieval_model == "user2" else "bge"
    head_entry = manifest["models"]["answerability"][answerability_key]
    head_path = ROOT / head_entry["path"]
    if _sha256(head_path) != head_entry["sha256"]:
        raise ManifestMismatch(f"Answerability head changed: {head_path}")
    safety_path = ROOT / manifest["models"]["safety"]["manifest_path"]
    if _sha256(safety_path) != manifest["models"]["safety"]["manifest_sha256"]:
        raise ManifestMismatch("Safety manifest changed")

    return {
        "classifier_artifact": _relative(classifier_artifact),
        "classifier_sha256": _sha256(classifier_artifact),
        "classifier_model_version": (
            f"sklearn-v{artifact.version}-rows{artifact.trained_rows}-"
            + ",".join(f"{target}:{model}" for target, model in actual_names.items())
        ),
        "retrieval_model": retrieval_model,
        "retrieval_index": _relative(resolved_index),
        "retrieval_index_sha256": metadata["sha256"],
        "retrieval_index_fingerprint": metadata["fingerprint"],
        "answerability_head": head_entry["path"],
        "answerability_head_sha256": head_entry["sha256"],
        "answerability_threshold": head_entry["threshold"],
        "corpus_sha256": retrieval["corpus"]["sha256"],
        "safety_manifest_sha256": manifest["models"]["safety"]["manifest_sha256"],
    }
