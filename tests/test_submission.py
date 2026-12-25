import csv
from pathlib import Path

import pytest
from scripts.build_submission import DELIVERY_COLUMNS, build, evaluate
from scripts.run_dataset_batch import OUTPUT_COLUMNS, write_csv


def write_rows(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def sample() -> tuple[dict, dict]:
    source = {
        "request_id": "REQ-100001",
        "client_id": "demo",
        "channel": "web_chat",
        "created_at": "2026-12-01T10:00:00+03:00",
        "text": "Синтетический вопрос для проверки экспорта",
        "client_segment": "mass",
        "active_products": "cards",
        "tenure_months": "1",
        "label_source": "human",
        "category": "cards",
        "subcategory": "card_delivery",
        "complexity": "simple",
        "priority": "critical",
        "resolution_type": "escalated",
    }
    prediction = {
        "request_id": source["request_id"],
        "category": "",
        "subcategory": "",
        "complexity": "",
        "priority": "",
        "resolution_type": "escalated",
        "decision": "escalated",
    }
    return source, prediction


def test_safety_stopped_classification_is_counted_as_error(tmp_path):
    source, prediction = sample()
    dataset, predictions = tmp_path / "input.csv", tmp_path / "predictions.csv"
    write_rows(dataset, [source])
    write_rows(predictions, [prediction])

    summary, classes = evaluate(dataset, predictions)

    metrics = summary["slices"]["human_rows"]
    assert metrics["rows"] == 1
    assert metrics["classification"]["category"]["macro_f1"] == 0
    assert metrics["classification"]["category"]["missing_predictions"] == 1
    category = next(
        row for row in classes if row["slice"] == "human_rows" and row["target"] == "category"
    )
    assert category["support"] == 1
    assert category["recall"] == 0
    assert metrics["routing"]["false_resolve"]["rate_among_auto_decisions"] is None
    assert metrics["routing"]["critical_escalation_recall"]["rate"] == 1
    assert summary["dataset"]["complete"] is False
    assert len(summary["dataset"]["missing_ids"]) == 1999


@pytest.mark.parametrize("problem", ["duplicate", "missing", "unexpected", "invalid_decision"])
def test_export_rejects_broken_correspondence(tmp_path, problem):
    source, prediction = sample()
    other = {**source, "request_id": "REQ-100002"}
    predicted = [prediction, {**prediction, "request_id": other["request_id"]}]
    if problem == "duplicate":
        predicted[1] = prediction
    elif problem == "missing":
        predicted.pop()
    elif problem == "unexpected":
        predicted[1] = {**prediction, "request_id": "REQ-199999"}
    else:
        predicted[1]["decision"] = "pending"
    dataset, predictions = tmp_path / "input.csv", tmp_path / "predictions.csv"
    write_rows(dataset, [source, other])
    write_rows(predictions, predicted)

    with pytest.raises(ValueError):
        evaluate(dataset, predictions)


def test_unique_slice_does_not_inflate_support_with_copies(tmp_path):
    source, prediction = sample()
    other = {**source, "request_id": "REQ-100002"}
    dataset, predictions = tmp_path / "input.csv", tmp_path / "predictions.csv"
    write_rows(dataset, [source, other])
    write_rows(predictions, [prediction, {**prediction, "request_id": other["request_id"]}])

    summary, _ = evaluate(dataset, predictions)

    assert summary["slices"]["human_rows"]["rows"] == 2
    assert summary["slices"]["unique_text_groups"]["rows"] == 1


def test_missing_official_ids_stop_build_before_starting_api(tmp_path):
    source, _ = sample()
    dataset = tmp_path / "input.csv"
    write_rows(dataset, [source])

    with pytest.raises(ValueError, match="Expected 2000 official IDs"):
        build(dataset, tmp_path / "output", allow_incomplete=False)
    assert not (tmp_path / "output").exists()


@pytest.mark.parametrize("mode", ["legacy", "sidecar", "extended", "pending"])
def test_route_metrics_require_delivery_without_changing_submission_schema(tmp_path, mode):
    source, prediction = sample()
    dataset, predictions = tmp_path / "input.csv", tmp_path / "predictions.csv"
    write_rows(dataset, [source])
    prediction.update(
        decision="auto",
        resolution_type="auto",
        delivery_status="sent",
        ticket_status="auto-resolved",
    )
    if mode == "pending":
        prediction.update(ticket_status="queued", delivery_status="not_sent")
    delivery = None
    if mode in {"sidecar", "legacy"}:
        write_csv(predictions, OUTPUT_COLUMNS, [prediction])
        assert "ticket_status" not in predictions.read_text(encoding="utf8")
        if mode == "sidecar":
            delivery = tmp_path / "delivery.csv"
            write_csv(delivery, DELIVERY_COLUMNS, [prediction])
    else:
        write_rows(predictions, [prediction])
    summary, _ = evaluate(dataset, predictions, delivery=delivery)
    routing = summary["slices"]["human_rows"]["routing"]
    if mode == "legacy":
        assert routing["delivery_evidence"] == "unavailable"
        assert routing["containment"]["rate"] is None
        assert routing["false_resolve"]["rate_of_all_labeled_flow_requests"] is None
    elif mode == "pending":
        assert routing["containment"]["rate"] == 0
        assert routing["unconfirmed_or_failed"] == 1
    else:
        assert routing["containment"]["rate"] == 1
        assert routing["false_resolve"]["rate_among_auto_decisions"] == 1
    assert routing["critical_escalation_recall"]["rate"] == 0


def test_submission_server_does_not_inherit_live_dispatch_or_paid_provider(tmp_path, monkeypatch):
    source, _ = sample()
    dataset = tmp_path / "input.csv"
    write_rows(dataset, [source])
    monkeypatch.setenv("REDIS_URL", "redis://example.invalid:6379/0")
    monkeypatch.setenv("L2_DRAFT_PROVIDER", "openrouter")
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-only")
    monkeypatch.setenv("OPENROUTER_BUDGET_MICROUSD", "10")
    monkeypatch.setattr("scripts.build_submission.subprocess.check_output", lambda *a, **k: "test")
    monkeypatch.setattr("scripts.build_submission.subprocess.run", lambda *a, **k: None)

    class ServerIntercepted(Exception):
        pass

    def inspect_server(args, *, env, **kwargs):
        assert "uvicorn" in args
        assert env["L2_DRAFT_PROVIDER"] == "rules"
        assert "REDIS_URL" not in env
        assert not any(k.startswith("OPENROUTER_") for k in env)
        raise ServerIntercepted

    monkeypatch.setattr("scripts.build_submission.subprocess.Popen", inspect_server)
    with pytest.raises(ServerIntercepted):
        build(dataset, tmp_path / "output", allow_incomplete=True)
