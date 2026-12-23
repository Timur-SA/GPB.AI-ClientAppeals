import os
import subprocess
import sys
from pathlib import Path
from textwrap import dedent

import pytest

API_SMOKE = dedent("""
    import importlib.abc
    import os
    import sys

    if os.environ.get("BLOCK_ML_IMPORTS") == "1":
        class NoMLPackages(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname.split(".")[0] in {"numpy", "pandas", "sklearn"}:
                    raise ModuleNotFoundError(f"No module named '{fullname}'")

        sys.meta_path.insert(0, NoMLPackages())

    from fastapi.testclient import TestClient
    from pipeline.agent_intake.main import app

    with TestClient(app) as client:
        assert client.get("/healthz").json() == {"status": "ok"}
        response = client.post("/v1/messages", json={
            "text": "Где взять выписку?",
            "channel": "web_chat",
            "client_id": "test-client",
            "attachments_meta": [],
            "timestamp": "2026-12-11T12:00:00+03:00",
        })
        assert response.status_code == 201, response.text
        accepted = response.json()
        assert accepted["decision"] == "l2", accepted
        trace = client.get(f"/v1/requests/{accepted['request_id']}/trace").json()
        event = next(item for item in trace["trace"] if item["node"] == "classification")
        assert event["details"]["source"] == "keyword_stub", event
        assert event["is_stub"] is True, event

    if os.environ.get("BLOCK_ML_IMPORTS") == "1":
        assert not {"numpy", "pandas", "sklearn"}.intersection(sys.modules)
""")


def run_api_smoke(tmp_path: Path, *, artifact: Path | None = None, block_ml: bool = False) -> None:
    env = os.environ.copy()
    env.pop("CLASSIFIER_ARTIFACT", None)
    env.pop("CLASSIFIER_CONFIDENCE_THRESHOLD", None)
    env["AGENT_DB_PATH"] = str(tmp_path / "agent.sqlite3")
    env["AGENT_PROFILE"] = "development"
    env["PYTHONIOENCODING"] = "utf-8"
    env["BLOCK_ML_IMPORTS"] = "1" if block_ml else "0"
    if artifact is not None:
        env["CLASSIFIER_ARTIFACT"] = str(artifact)
    result = subprocess.run(
        [sys.executable, "-c", API_SMOKE],
        cwd=Path(__file__).resolve().parents[1],
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_api_serves_requests_without_ml_packages(tmp_path: Path) -> None:
    run_api_smoke(tmp_path, block_ml=True)


@pytest.mark.parametrize(
    "payload",
    [b"\x80\xff.", b"cmissing_classifier_test_module\nModel\n."],
    ids=["unsupported-protocol", "missing-module"],
)
def test_api_falls_back_when_artifact_cannot_be_deserialized(
    tmp_path: Path, payload: bytes
) -> None:
    artifact = tmp_path / "broken.pkl"
    artifact.write_bytes(payload)
    run_api_smoke(tmp_path, artifact=artifact)


@pytest.fixture(scope="module")
def trained_artifact(tmp_path_factory: pytest.TempPathFactory) -> Path:
    from pipeline.classification.model import save_artifact, train_classifier
    from pipeline.evaluation import load_holdout_split, load_synthetic_train

    artifact = train_classifier(load_holdout_split().train, load_synthetic_train())
    path = tmp_path_factory.mktemp("runtime-classifier") / "classifier.pkl"
    save_artifact(artifact, path)
    return path


@pytest.mark.parametrize(
    ("text", "decision", "reason", "queue"),
    [
        ("Разблокируйте карту", "escalated", "financial_action", "human_review"),
        ("Где взять выписку по счёту", "auto", "request_validated", "accounts"),
    ],
)
def test_trained_classifier_preserves_financial_escalation_and_safe_auto(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    trained_artifact: Path,
    text: str,
    decision: str,
    reason: str,
    queue: str,
) -> None:
    from fastapi.testclient import TestClient
    from pipeline.agent_intake.main import create_app

    monkeypatch.setattr("pipeline.classification.factory.DEFAULT_ARTIFACT", str(trained_artifact))
    with TestClient(create_app(tmp_path / "agent.sqlite3")) as client:
        response = client.post(
            "/v1/messages",
            json={
                "text": text,
                "channel": "web_chat",
                "client_id": "test-client",
                "attachments_meta": [],
                "timestamp": "2026-12-11T12:00:00+03:00",
            },
        )
        assert response.status_code == 201
        accepted = response.json()
        assert accepted["decision"] == decision
        assert accepted["reasons"] == [reason]
        ticket = client.get(f"/v1/tickets/{accepted['request_id']}").json()
        assert ticket["queue"] == queue
        assert ticket["escalation_reason"] == (reason if decision == "escalated" else None)
        trace = client.get(f"/v1/requests/{accepted['request_id']}/trace").json()["trace"]
        event = next(item for item in trace if item["node"] == "classification")
        assert event["details"]["source"] == "sklearn"
        assert event["is_stub"] is False
