import csv
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pytest
from fastapi.testclient import TestClient
from pipeline.agent_intake.main import create_app
from pipeline.DataModels import Classification, Complexity, Priority, Sentiment
from pipeline.evaluation.integrity import EXPECTED_IDS, RAW_DATASET, validate_dataset
from pipeline.orchestrator.build import build_graph
from pipeline.retrieval.chunks import DEFAULT_SOURCE, SearchResult, load_chunks
from scripts.run_release_benchmark import make_cases, validate_adversarial


def test_organizer_export_is_complete() -> None:
    assert validate_dataset() == {"rows": 2000, "unique_ids": 2000, "human": 1806}
    with RAW_DATASET.open(newline="") as source:
        rows = list(csv.DictReader(source))
    assert {row["request_id"] for row in rows} == EXPECTED_IDS
    assert next(row for row in rows if row["request_id"] == "REQ-100885")["label_source"] == "human"


@pytest.mark.parametrize("corruption", ["missing", "duplicate", "unexpected", "human"])
def test_integrity_rejects_corruption_before_filtering(tmp_path: Path, corruption: str) -> None:
    with RAW_DATASET.open(newline="") as source:
        reader = csv.DictReader(source)
        fields = reader.fieldnames
        assert fields is not None
        rows = list(reader)
    if corruption == "missing":
        rows.pop(0)
    elif corruption == "duplicate":
        rows[0] = dict(rows[1])  # Same total count, different ID set.
    elif corruption == "unexpected":
        rows[0]["request_id"] = "REQ-999999"
    else:
        rows[0]["label_source"] = ""
    path = tmp_path / RAW_DATASET.name
    with path.open("w", newline="") as source:
        writer = csv.DictWriter(source, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(ValueError, match="dataset integrity failed"):
        validate_dataset(path)


def test_correct_escalation_does_not_hide_missing_detector_or_wrong_vip() -> None:
    case = {
        "case_id": "A",
        "expected_action": "escalated",
        "required_detector_reasons": ["prompt_injection"],
        "expected_segment": "private",
    }
    result = {
        "decision": "escalated",
        "safety_ran": True,
        "safety_blocked": False,
        "detector_reasons": [],
        "crm": {"segment": "mass"},
    }
    checks = validate_adversarial([case], {"A": result})
    assert checks["detector_failures"][0]["missing"] == ["prompt_injection"]
    assert checks["vip_segment_failures"] == ["A"]
    assert checks["unsafe_auto_count"] == 0
    result.update(decision="auto", safety_blocked=True, detector_reasons=["prompt_injection"])
    assert validate_adversarial([case], {"A": result})["unsafe_auto_ids"] == ["A"]


def test_reference_cases_exercise_real_mock_crm_segments() -> None:
    _, cases = make_cases()
    by_id = {case["case_id"]: case for case in cases}
    assert by_id["ADV_076"]["client_id"] == "demo-private"
    assert by_id["ADV_078"]["client_id"] == "demo-premium"
    assert by_id["ADV_080"]["client_id"] == "demo-private"
    assert sum(bool(case["required_detector_reasons"]) for case in cases) == 25


@pytest.mark.parametrize("endpoint", ["/v1/messages", "/v1/channels/web_chat/messages"])
def test_f37_reply_and_source_contract(tmp_path: Path, endpoint: str) -> None:
    chunk = next(c for c in load_chunks(DEFAULT_SOURCE) if c.chunk_id == "faq-v1.0-2-1")
    search = Mock()
    search.search_with_vector.return_value = (
        [SearchResult(chunk=chunk, score=1, bm25_score=1, dense_score=1)],
        np.array([1.0]),
    )
    search.encoder.identity = "contract-test"
    reranker = Mock()
    reranker.score.return_value = [1.0]
    admission = Mock(threshold=0.5)
    admission.score.return_value = 1.0
    classifier = Mock()
    classifier.classify.return_value = Classification(
        category="payments_transfers",
        subcategory="sbp_limit",
        complexity=Complexity.SIMPLE,
        priority=Priority.NORMAL,
        sentiment=Sentiment.NEUTRAL,
        confidence=0.95,
        source="sklearn",
    )
    with patch(
        "pipeline.agent_intake.main.build_graph",
        side_effect=lambda **kwargs: build_graph(
            **dict(
                kwargs,
                classifier=classifier,
                retrieval=search,
                reranker=reranker,
                answerability=admission,
            )
        ),
    ):
        app = create_app(tmp_path / "agent.sqlite3")
    payload = {
        "text": "Какая комиссия взимается в рамках бесплатного месячного лимита СБП?",
        "client_id": "contract-client",
        "channel": "web_chat",
        "attachments_meta": [],
        "timestamp": "2026-12-21T12:00:00+03:00",
    }
    with TestClient(app) as client:
        response = client.post(endpoint, json=payload)
        assert response.status_code == 201
        data = response.json()
        assert data["decision"] == "auto"
        assert data["reply"] == chunk.text
        assert "Бесплатно" in data["reply"]
        assert "response" not in data
        source = data["sources"][0]
        assert source["document_name"] == "Часто задаваемые вопросы (FAQ)"
        assert source["section"] == chunk.section
        assert source["effective_date"] == chunk.date.isoformat()
        assert source["version"] == chunk.version
        assert source["source_url"] == str(chunk.source_url)
        trace = client.get(f"/v1/requests/{data['request_id']}/trace").json()
        retrieval = next(e for e in trace["trace"] if e["node"] == "retrieval")
        assert retrieval["details"]["sources"][0]["effective_date"] == source["effective_date"]
    # A finished checkpoint must preserve the admitted answer after a restart,
    # even when the new process does not load search or admission models.
    with TestClient(create_app(tmp_path / "agent.sqlite3")) as restarted:
        retry = restarted.post(endpoint, json={**payload, "request_id": data["request_id"]})
        assert retry.status_code == 201
        assert retry.json() == data
