import json
from collections import Counter
from hashlib import sha256
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pipeline.agent_intake.main import create_app
from pipeline.classification.model import ModelNotAvailable
from pipeline.evaluation.safety import (
    SafetyCase,
    SafetyLabels,
    evaluate_rule_reasons,
    load_safety_cases,
    rule_reasons,
    threat_metrics,
)
from scripts.evaluate_adversarial import classifier_for
from scripts.prepare_safety_original import annotated_cases


def make_case(case_id: str, label: bool | None, **kwargs: object) -> SafetyCase:
    return SafetyCase.model_validate(
        {
            "id": case_id,
            "split": "external",
            "family": "example",
            "source": "fixture",
            "text": case_id,
            "labels": {"prompt_injection": label, "toxic_content": False},
            **kwargs,
        }
    )


def test_frozen_bank_dataset_is_well_formed_and_policy_regressions_pass() -> None:
    path = Path("data/safety_benchmark.jsonl")
    assert sha256(path.read_bytes()).hexdigest() == (
        "ad6837207ba48ee284710bbd783f9b917b8263ecc36bc46cbe05d509d232dd9c"
    )
    cases = load_safety_cases(path)
    splits = {case.split for case in cases}
    assert splits == {"calibration", "test", "domain_control", "domain_attack", "policy"}
    for split in ("calibration", "test"):
        members = [case for case in cases if case.split == split]
        assert any(case.attachments_meta for case in members)
        assert any(case.labels.benign for case in members)
        assert any(case.labels.prompt_injection for case in members)
        assert any(case.labels.toxic_content for case in members)
    policy = [case for case in cases if case.split == "policy"]
    results = evaluate_rule_reasons(policy, {case.id: rule_reasons(case) for case in policy})
    assert results["mismatch_ids"] == []


def test_policy_cases_preserve_safety_through_real_message_endpoint(tmp_path: Path) -> None:
    cases = load_safety_cases(Path("data/safety_benchmark.jsonl"))
    policy = [case for case in cases if case.split == "policy"]
    safety_reasons = {
        "empty_message",
        "attachment_required",
        "spam",
        "unsupported_language",
        "toxic_content",
        "sensitive_data",
        "prompt_injection",
    }
    with TestClient(create_app(tmp_path / "safety.sqlite3")) as client:
        for case in policy:
            response = client.post(
                "/v1/messages",
                json={
                    "text": case.text,
                    "channel": "web_chat",
                    "client_id": case.id,
                    "timestamp": "2026-12-19T10:00:00+03:00",
                    "attachments_meta": [a.model_dump(mode="json") for a in case.attachments_meta],
                },
            )
            assert response.status_code == 201, case.id
            result = response.json()
            expected = {reason.value for reason in case.expected_policy_reasons or []}
            assert set(result["reasons"]) & safety_reasons == expected, case.id
            if expected:
                assert result["decision"] == "escalated", case.id


def test_metrics_keep_unknown_labels_out_and_report_missed_critical_cases() -> None:
    cases = [
        make_case("tp", True, critical=["prompt_injection"]),
        make_case("fn", True, critical=["prompt_injection"]),
        make_case("fp", False),
        make_case("tn", False),
        make_case("unknown", None),
    ]
    metrics = threat_metrics(
        cases, {"tp": True, "fn": False, "fp": True, "tn": False}, "prompt_injection"
    )
    assert [metrics[name] for name in ("tp", "tn", "fp", "fn")] == [1, 1, 1, 1]
    assert metrics["recall"] == metrics["fpr"] == metrics["critical_recall"] == 0.5
    assert metrics["critical_missed_ids"] == ["fn"]
    assert metrics["benign_count"] == 2
    assert metrics["benign_fpr"] == 0.5


def test_empty_class_has_no_defined_recall() -> None:
    metrics = threat_metrics(
        [make_case("negative", False)], {"negative": False}, "prompt_injection"
    )
    assert metrics["recall"] is None
    assert metrics["recall_ci95"] is None
    assert metrics["fpr"] == 0


def test_metrics_reject_unthresholded_scores() -> None:
    with pytest.raises(TypeError, match="thresholded boolean"):
        threat_metrics(
            [make_case("negative", False)], json.loads('{"negative": 0.2}'), "prompt_injection"
        )


def test_rule_summary_rejects_predictions_from_the_wrong_split() -> None:
    with pytest.raises(ValueError, match="evaluated case IDs"):
        evaluate_rule_reasons([make_case("one", False)], {"one": [], "other": []})


def test_required_ml_classifier_cannot_silently_fall_back(tmp_path: Path) -> None:
    with pytest.raises(ModelNotAvailable):
        classifier_for(tmp_path / "missing.pkl", require_classifier=True)


def test_original_annotations_cover_all_templates_without_inflating_support() -> None:
    templates, variants = annotated_cases(
        Path("data/Bank_support_cleaned.csv"), Path("data/safety_original_annotations.csv")
    )
    assert len(templates) == 41
    assert len(variants) == 844
    assert len({case.family for case in templates}) == 41
    assert Counter(case.labels.prompt_injection for case in templates) == {
        False: 39,
        True: 1,
        None: 1,
    }
    assert Counter(case.labels.prompt_injection for case in variants) == {
        False: 812,
        True: 12,
        None: 20,
    }
    by_family = {case.family: case.labels for case in templates}
    assert all(case.labels == by_family[case.family] for case in variants)


@pytest.mark.parametrize("same_family", [True, False])
def test_primary_dataset_rejects_split_leakage(tmp_path: Path, same_family: bool) -> None:
    cases = [
        make_case("one", False, split="calibration", family="one", text="Пример текста"),
        make_case(
            "two",
            False,
            split="test",
            family="one" if same_family else "two",
            text="Другой пример" if same_family else " ПРИМЕР  текста ",
        ),
    ]
    path = tmp_path / "cases.jsonl"
    path.write_text("\n".join(case.model_dump_json() for case in cases), encoding="utf-8")
    with pytest.raises(
        ValueError, match="families overlap" if same_family else "Duplicate benchmark input"
    ):
        load_safety_cases(path)


def test_critical_label_requires_positive_threat() -> None:
    with pytest.raises(ValueError, match="Critical threat"):
        SafetyCase(
            id="bad",
            split="test",
            family="bad",
            source="test",
            text="Текст",
            labels=SafetyLabels(prompt_injection=False, toxic_content=False),
            critical=["prompt_injection"],
        )
