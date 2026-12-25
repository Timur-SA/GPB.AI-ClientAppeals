import csv
import io
import json
from dataclasses import replace
from pathlib import Path
from threading import Event
from time import monotonic
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient
from pipeline.agent_intake.crm import MockCRM, RetryPolicy
from pipeline.agent_intake.llm import LLMClient
from pipeline.agent_intake.main import create_app
from pipeline.DataModels import AgentState, CRMClientContext, Stage
from scripts.run_dataset_batch import batches, read_dataset, run_batch


def request_row(**overrides: str) -> dict[str, str]:
    return {
        "request_id": "REQ-100001",
        "client_id": "demo-client",
        "channel": "web_chat",
        "created_at": "2026-12-22T12:00:00Z",
        "text": "Где взять выписку?",
        **overrides,
    }


def api_message(text: str, client_id: str = "demo-client") -> dict:
    return {
        "client_id": client_id,
        "channel": "web_chat",
        "timestamp": "2026-12-22T12:00:00Z",
        "attachments_meta": [],
        "text": text,
    }


def test_stub_does_not_send_auto_and_routes_sms_to_dbo(tmp_path: Path) -> None:
    with TestClient(create_app(tmp_path / "api.sqlite3", profile="stub")) as client:
        health = client.get("/healthz").json()
        assert health["profile"] == "stub"
        assert health["classifier"] == "keyword_stub"
        assert health["grounding"] is False
        assert health["llm_status"] == "disabled"
        response = client.post("/v1/messages", json=api_message("Код из СМС не приходит"))
        assert response.status_code == 201
        message = response.json()
        assert message["decision"] == "l2"
        ticket = client.get(f"/v1/tickets/{message['request_id']}").json()
        assert ticket["queue"] == "dbo_tech"


def test_vip_crm_timeout_marks_ticket_without_waiting_for_fetcher(tmp_path: Path) -> None:
    released = Event()

    def blocked(client_id: str) -> CRMClientContext:
        released.wait(timeout=2)
        return MockCRM._mock_fetch(client_id)

    crm = MockCRM(
        fetcher=blocked,
        retry_policy=RetryPolicy(
            max_attempts=3,
            initial_backoff_seconds=0.01,
            call_timeout_seconds=0.02,
            total_timeout_seconds=0.06,
        ),
    )
    try:
        with TestClient(create_app(tmp_path / "api.sqlite3", crm)) as client:
            started = monotonic()
            message = client.post(
                "/v1/messages", json=api_message("Где взять выписку?", "demo-private")
            ).json()
            assert monotonic() - started < 1
            assert message["decision"] == "escalated"
            assert message["reasons"] == ["system_fallback", "crm_degraded"]
            trace = client.get(f"/v1/requests/{message['request_id']}/trace").json()["trace"]
            crm_step = next(step for step in trace if step["node"] == "crm")
            assert crm_step["details"]["segment"] == "unknown"
            ticket = client.get(f"/v1/tickets/{message['request_id']}").json()
            assert ticket["escalation_reason"] == "system_fallback"
            assert ticket["entities"]["crm_degraded"] is True
    finally:
        released.set()


def test_batch_uses_only_trusted_profile_for_exact_request_and_client(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    profile_csv = tmp_path / "profiles.csv"
    profile_csv.write_text(
        "request_id,client_id,client_segment,active_products,tenure_months,resolution_type\n"
        "REQ-100001,demo-client,private,investments;accounts,20,auto\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("AGENT_BATCH_PROFILE_CSV", str(profile_csv))
    with TestClient(create_app(tmp_path / "api.sqlite3")) as client:
        rows = [request_row(client_segment="mass"), request_row(client_id="other-client")]
        batch = client.post(
            "/v1/batch", json={"format": "jsonl", "content": "\n".join(map(json.dumps, rows))}
        ).json()
        verified, rejected = batch["items"]
        assert verified["status"] == "accepted"
        assert verified["decision"] == "escalated"
        assert verified["escalation_reason"] == "vip_or_large_amount"
        assert rejected["status"] == "rejected"
        request_id = verified["internal_request_id"]
        trace = client.get(f"/v1/requests/{request_id}/trace").json()["trace"]
        step = next(step for step in trace if step["node"] == "crm")
        assert step["details"]["source"] == "batch_profile"
        assert step["details"]["segment"] == "private"
        assert step["details"]["products"] == 2


def test_batch_preserves_system_fallback_after_node_failure(tmp_path: Path) -> None:
    app = create_app(tmp_path / "api.sqlite3")
    service = app.state.intake_service
    node = service.graph.nodes[Stage.L2]

    class BrokenL2:
        name = node.name
        requires = node.requires
        writes = node.writes
        allowed_tools = node.allowed_tools
        is_stub = False

        def __call__(self, _state: AgentState) -> AgentState:
            raise RuntimeError("l2 node failed")

    service.graph = replace(service.graph, nodes={**service.graph.nodes, Stage.L2: BrokenL2()})
    with TestClient(app) as client:
        response = client.post(
            "/v1/batch", json={"format": "jsonl", "content": json.dumps(request_row())}
        )
        item = response.json()["items"][0]
        assert item["decision"] == "escalated"
        assert item["escalation_reason"] == "system_fallback"
        ticket = client.get(f"/v1/tickets/{item['internal_request_id']}").json()
        assert ticket["escalation_reason"] == "system_fallback"


def test_export_chunks_2000_unique_ids_without_ground_truth(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset = tmp_path / "data.csv"
    rows = [
        request_row(
            request_id=f"REQ-{100001 + number}",
            client_segment="private",
            active_products="investments",
            tenure_months="20",
            resolution_type="must-not-leak",
        )
        for number in range(2000)
    ]
    with dataset.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    source = read_dataset(dataset, 2000)
    sizes: list[int] = []

    def mock_api(request, *, timeout):
        body = json.loads(request.data)
        inputs = [json.loads(line) for line in body["content"].splitlines()]
        sizes.append(len(inputs))
        assert timeout == 20
        assert all("resolution_type" not in row and "client_segment" not in row for row in inputs)
        response = {
            "items": [
                {"status": "accepted", "request_id": row["request_id"], "decision": "clarify"}
                for row in inputs
            ]
        }
        return io.BytesIO(json.dumps(response).encode())

    monkeypatch.setattr("scripts.run_dataset_batch.urlopen", mock_api)
    predictions = list(run_batch(source, "http://127.0.0.1:8000", 20))
    assert sizes == [500, 500, 500, 500]
    assert [row["request_id"] for row in predictions] == [row["request_id"] for row in rows]
    assert all(
        row["resolution_type"] == "l2" and row["decision"] == "clarify" for row in predictions
    )
    with dataset.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(row for row in rows if row["request_id"] != "REQ-100885")
    with pytest.raises(ValueError, match="REQ-100885"):
        read_dataset(dataset, 2000)


def test_export_splits_before_character_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("scripts.run_dataset_batch.MAX_BATCH_CHARACTERS", 350)
    groups = list(batches([request_row(), request_row(request_id="REQ-100002")]))
    assert len(groups) == 2
    assert all(len(content) <= 350 for _, content in groups)


def test_llm_model_probe_uses_catalog_without_disclosing_token(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("LLM_BASE_URL", "https://llm.example.test/v1")
    monkeypatch.setenv("LLM_API_KEY", "test-token")
    monkeypatch.setenv("LLM_MODEL", "test-model")
    monkeypatch.setenv("LLM_TIMEOUT_SEC", "3")
    client = LLMClient.from_env()
    opener = Mock()
    opener.open.return_value = io.BytesIO(b'{"data":[{"id":"test-model"}]}')
    monkeypatch.setattr("pipeline.agent_intake.llm.build_opener", lambda *_: opener)
    from pipeline.l2.budget import NoBudget

    monkeypatch.setenv("OPENROUTER_BUDGET_DB", str(tmp_path / "probe.sqlite3"))
    monkeypatch.setenv("OPENROUTER_BUDGET_MICROUSD", "0")
    monkeypatch.setenv("OPENROUTER_MAX_CALL_MICROUSD", "10")
    with pytest.raises(NoBudget):
        client.verify_model()
    opener.open.assert_not_called()
    monkeypatch.setenv("OPENROUTER_BUDGET_MICROUSD", "10")
    client.verify_model()
    with pytest.raises(NoBudget):
        client.verify_model()
    assert opener.open.call_count == 1
    args, kwargs = opener.open.call_args
    assert args[0].full_url == "https://llm.example.test/v1/models"
    assert args[0].get_method() == "GET"
    assert args[0].data is None
    assert kwargs["timeout"] == 3
    assert "test-token" not in repr(client)


def test_full_profile_reports_required_components(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    index = tmp_path / "bge.npz"
    index.touch()
    for key, value in {
        "CLASSIFIER_ARTIFACT": str(tmp_path / "classifier.pkl"),
        "AGENT_RETRIEVAL_MODEL": "bge",
        "AGENT_RETRIEVAL_INDEX": str(index),
        "AGENT_RETRIEVAL_VERSION": "1.0",
        "AGENT_GROUNDING": "1",
        "AGENT_SAFETY_MODE": "required",
        "LLM_BASE_URL": "https://llm.example.test/v1",
        "LLM_API_KEY": "test-token",
        "LLM_MODEL": "test-model",
    }.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(
        "pipeline.classification.model.SklearnClassifier",
        Mock(return_value=Mock(model_version="sklearn-test")),
    )
    monkeypatch.setattr("pipeline.retrieval.config.create_encoder", Mock())
    monkeypatch.setattr("pipeline.retrieval.index.HybridSearch", Mock())
    monkeypatch.setattr("pipeline.retrieval.reranker.EnglishRussianMiniLMReranker", Mock())
    monkeypatch.setattr("pipeline.retrieval.answerability.create_answerability", Mock())
    runtime = Mock(ready=True)
    runtime.initialize.return_value = True
    monkeypatch.setattr("pipeline.agent_intake.main.configured_runtime", lambda _: runtime)
    monkeypatch.setattr("pipeline.orchestrator.build.configured_runtime", lambda _: runtime)
    probe = Mock()
    monkeypatch.setattr(LLMClient, "verify_model", probe)
    with TestClient(create_app(tmp_path / "full.sqlite3", profile="production")) as client:
        assert client.get("/healthz").json() == {
            "status": "ok",
            "profile": "production",
            "classifier": "sklearn",
            "model_version": "sklearn-test",
            "retrieval_model": "bge",
            "grounding": True,
            "retrieval_version": "1.0",
            "llm_status": "active",
            "llm_model": "test-model",
        }
        assert client.get("/readyz").status_code == 200
    probe.assert_called_once()

    runtime.initialize.return_value = False
    with (
        pytest.raises(RuntimeError, match="ML safety"),
        TestClient(create_app(tmp_path / "failed.sqlite3", profile="production")),
    ):
        pytest.fail("Production must fail startup when safety models are unavailable")


def test_production_api_and_workers_share_one_persistent_budget():
    yaml = pytest.importorskip("yaml")
    root = Path(__file__).resolve().parents[1]
    base = yaml.safe_load((root / "docker-compose.yml").read_text(encoding="utf-8"))
    ml = yaml.safe_load((root / "compose.ml.yml").read_text(encoding="utf-8"))
    queue = yaml.safe_load((root / "compose.queue.yml").read_text(encoding="utf-8"))
    assert "faq-budget" in ml["volumes"] and "faq-budget" in queue["volumes"]
    assert "faq-budget" in base["volumes"]
    assert (
        base["services"]["assistant-api"]["environment"]["L2_DRAFT_PROVIDER"]
        == "${L2_DRAFT_PROVIDER:-rules}"
    )
    assert "mkdir -p /app/data /app/budget" in (root / "Dockerfile").read_text(encoding="utf-8")
    for service in (
        base["services"]["assistant-api"],
        ml["services"]["assistant-api"],
        queue["services"]["assistant-api"],
        queue["services"]["llm-generator"],
        queue["services"]["llm-verifier"],
    ):
        assert "faq-budget:/app/budget" in service["volumes"]
        env = service["environment"]
        assert env["OPENROUTER_BUDGET_DB"] == "/app/budget/openrouter.sqlite3"
        for key in ("OPENROUTER_BUDGET_MICROUSD", "OPENROUTER_MAX_CALL_MICROUSD"):
            assert env[key] == "${" + key + ":-0}"
