import copy
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from pipeline.release_manifest import (
    MANIFEST_PATH,
    ROOT,
    ManifestMismatch,
    load_release_manifest,
    verify_release_manifest,
    verify_runtime_artifacts,
)
from pipeline.retrieval.index import read_index_metadata
from scripts.run_final_batch import DEFAULT_DATASET, read_dataset_with_coverage


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_release_manifest_matches_code_data_and_config() -> None:
    manifest = verify_release_manifest()

    assert manifest == load_release_manifest(MANIFEST_PATH)
    assert manifest["schema"] == "gpb-s5-02-release-v1"
    assert manifest["ticket"] == "GPB-74"
    assert manifest["profile"]["retrieval_model"] == "bge"
    assert manifest["profile"]["safety_mode"] == "required"
    assert manifest["models"]["classifier"]["model_version"] == (
        "sklearn-v2-rows388-category:nb,subcategory:svc,complexity:nb,priority:svc"
    )
    assert manifest["models"]["retrieval"]["corpus"]["chunks"] == 88
    assert manifest["models"]["retrieval"]["corpus"]["document_versions"] == ["1.0"]
    assert set(manifest["models"]["retrieval"]["indexes"]) == {"bge", "user2", "small"}
    assert manifest["thresholds"]["classifier_confidence"] == 0.5
    assert manifest["thresholds"]["taxonomy_confidence_cap"] == 0.49
    assert manifest["thresholds"]["faq_cache_similarity"] == 0.95
    assert manifest["thresholds"]["answerability"] == {
        "bge": 0.5103469858914907,
        "user2": 0.8314122425416424,
    }
    assert manifest["models"]["safety"]["manifest_sha256"] == (
        "4b107744bfd0b6333979bdb6a05da69983f0b9ab179441e0b47670f6e1d7a7cc"
    )


def test_pinned_text_inputs_use_lf() -> None:
    for path in (
        MANIFEST_PATH,
        ROOT / "data" / "rag" / "gpb45_all_chunks.jsonl",
        ROOT / "data" / "rag" / "gpb58" / "answerability-head.json",
        ROOT / "data" / "rag" / "gpb58" / "answerability-head-user2.json",
    ):
        assert b"\r\n" not in path.read_bytes(), f"{path} must use LF line endings"


def test_release_manifest_rejects_tampered_threshold() -> None:
    manifest = copy.deepcopy(load_release_manifest())
    manifest["thresholds"]["classifier_confidence"] = 0.99

    with pytest.raises(ManifestMismatch, match="thresholds"):
        verify_release_manifest(manifest)


def test_index_metadata_reads_fingerprint_without_weights(tmp_path: Path) -> None:
    path = tmp_path / "index.npz"
    vectors = np.eye(3, dtype=np.float32)
    np.savez(path, fingerprint="pinned-fingerprint", vectors=vectors)

    metadata = read_index_metadata(path)

    assert metadata["fingerprint"] == "pinned-fingerprint"
    assert metadata["rows"] == 3
    assert metadata["dimension"] == 3
    assert metadata["dtype"] == "float32"
    assert metadata["sha256"] == _sha256(path)


@pytest.mark.skipif(
    not (ROOT / "artifacts" / "classifier.pkl").is_file()
    or not (ROOT / "artifacts" / "retrieval" / "user2-small.npz").is_file(),
    reason="Local trained artifacts are absent",
)
def test_runtime_artifacts_match_manifest() -> None:
    manifest = load_release_manifest()
    report = verify_runtime_artifacts(
        manifest,
        classifier_artifact=ROOT / "artifacts" / "classifier.pkl",
        retrieval_model="user2",
        index_path=ROOT / "artifacts" / "retrieval" / "user2-small.npz",
    )

    assert report["retrieval_model"] == "user2"
    assert (
        report["retrieval_index_fingerprint"]
        == (manifest["models"]["retrieval"]["indexes"]["user2"]["index_fingerprint"])
    )
    assert report["answerability_threshold"] == 0.8314122425416424
    assert report["classifier_model_version"] == manifest["models"]["classifier"]["model_version"]


def test_dataset_covers_all_official_ids() -> None:
    rows, coverage = read_dataset_with_coverage(DEFAULT_DATASET, 2000)

    assert len(rows) == 2000
    assert coverage["file_rows"] == 2000
    assert coverage["complete"] is True
    assert coverage["missing_expected_ids"] == []
    assert coverage["unexpected_request_ids"] == []


def test_dataset_coverage_reports_missing_official_id(tmp_path: Path) -> None:
    rows, _ = read_dataset_with_coverage(DEFAULT_DATASET, 2000)
    incomplete = tmp_path / "incomplete.csv"
    with incomplete.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(row for row in rows if row["request_id"] != "REQ-100885")

    _, coverage = read_dataset_with_coverage(incomplete, 2000, allow_incomplete=True)

    assert coverage["file_rows"] == 1999
    assert coverage["complete"] is False
    assert coverage["missing_expected_ids"] == ["REQ-100885"]
    assert coverage["unexpected_request_ids"] == []
    with pytest.raises(ValueError, match="REQ-100885"):
        read_dataset_with_coverage(incomplete, 2000)


def test_final_batch_deliverables_are_self_consistent() -> None:
    output_dir = ROOT / "results" / "final_batch"
    summary = json.loads((output_dir / "summary.json").read_text(encoding="utf-8"))
    predictions_path = output_dir / "predictions.csv"
    with predictions_path.open(encoding="utf-8", newline="") as stream:
        predictions = list(csv.DictReader(stream))

    assert summary["ticket"] == "GPB-74"
    assert summary["task"] == "S5-02"
    assert summary["manifest"]["sha256"] == _sha256(MANIFEST_PATH)
    assert predictions_path.is_file()
    assert _sha256(predictions_path) == summary["predictions"]["sha256"]
    assert len(predictions) == summary["predictions"]["rows"] == summary["batch"]["records"]
    source, coverage = read_dataset_with_coverage(DEFAULT_DATASET, 2000)
    assert [row["request_id"] for row in predictions] == [row["request_id"] for row in source]
    assert summary["dataset"] == coverage
    assert sum(summary["batch"]["route_counts"].values()) == len(predictions)
    assert summary["batch"]["accepted"] == len(predictions)
    assert summary["batch"]["rejected"] == 0

    showcase = json.loads((output_dir / "showcase_cases.json").read_text(encoding="utf-8"))
    assert {case["key"] for case in showcase["cases"]} == {
        "auto-faq",
        "l2-specialist",
        "escalated-safety",
    }
    assert {case["decision"] for case in showcase["cases"]} == {"auto", "l2", "escalated"}
    for case in showcase["cases"]:
        trace_path = ROOT / case["trace_path"]
        assert trace_path.is_file()
        assert _sha256(trace_path) == case["trace_sha256"]
        trace_payload = json.loads(trace_path.read_text(encoding="utf-8"))
        assert trace_payload["request_id"] == case["request_id"]
        assert trace_payload["decision"] == case["decision"]
        classification = next(
            event for event in trace_payload["trace"] if event["node"] == "classification"
        )
        assert classification["is_stub"] is False
        assert classification["details"]["source"] == "sklearn"
        assert trace_payload["trace"][0]["details"]["input_snapshot"]["available"] is True
