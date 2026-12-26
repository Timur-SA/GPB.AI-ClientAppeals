import json
from math import exp
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from pipeline.agent_intake.main import create_app
from pipeline.retrieval import answerability, config
from pipeline.retrieval.chunks import DEFAULT_SOURCE
from pipeline.retrieval.dense import User2Encoder, Vectors
from pipeline.retrieval.index import build_index
from pipeline.retrieval.reranker import EnglishRussianMiniLMReranker


def test_user2_encoder_is_configured(monkeypatch: pytest.MonkeyPatch) -> None:
    assert config.INDEX_PATHS["user2"] == Path("artifacts/retrieval/user2-small.npz")
    assert User2Encoder.model_id == "deepvk/USER2-small"
    assert User2Encoder.dimension == 384

    sentinel = object()
    monkeypatch.setattr(config, "User2Encoder", lambda: sentinel)
    assert config.create_encoder("user2") is sentinel


def test_user2_encoder_uses_instruction_prefixes() -> None:
    class StubUser2Encoder(User2Encoder):
        def __init__(self) -> None:
            self.calls: list[tuple[list[str], bool]] = []

        def _encode(self, texts: list[str], *, truncate: bool = False) -> Vectors:
            self.calls.append((texts, truncate))
            return np.ones((len(texts), self.dimension), dtype=np.float32) / self.dimension**0.5

    encoder = StubUser2Encoder()
    vectors = encoder.passages(["документ"])
    encoder.query("вопрос")
    assert vectors.shape == (1, 384)
    assert encoder.calls == [
        (["search_document: документ"], False),
        (["search_query: вопрос"], True),
    ]


class StubUser2AnswerabilityEncoder:
    identity = User2Encoder.identity
    dimension = User2Encoder.dimension

    def query(self, text: str) -> Vectors:
        return np.ones(self.dimension, dtype=np.float32) / self.dimension**0.5

    def passages(self, texts: list[str]) -> Vectors:
        raise AssertionError("Проверка опоры не должна кодировать документы повторно")


def _user2_head() -> dict[str, object]:
    return {
        "format_version": 1,
        "encoder": User2Encoder.identity,
        "reranker": (
            f"{EnglishRussianMiniLMReranker.model_id}@{EnglishRussianMiniLMReranker.revision}"
        ),
        "score_scale": 5.0,
        "threshold": 0.5,
        "coefficients": [0.0] * User2Encoder.dimension + [1.0],
        "intercept": 0.0,
    }


def test_user2_answerability_uses_its_own_head(tmp_path: Path, monkeypatch) -> None:
    head = tmp_path / "answerability-head-user2.json"
    head.write_text(json.dumps(_user2_head()), encoding="utf-8")
    monkeypatch.setattr(answerability, "USER2_HEAD", head)
    encoder = StubUser2AnswerabilityEncoder()
    model = answerability.create_answerability(encoder)
    vector = encoder.query("вопрос").tolist()
    assert model.encoder is encoder
    assert model.score("вопрос", 2.5, vector, encoder.identity) == pytest.approx(
        1 / (1 + exp(-0.5)), abs=1e-12
    )


def test_user2_answerability_reports_missing_head(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(answerability, "USER2_HEAD", tmp_path / "missing-head.json")
    with pytest.raises(ValueError, match="USER2"):
        answerability.create_answerability(StubUser2AnswerabilityEncoder())


def test_checked_in_user2_head_is_compatible() -> None:
    encoder = StubUser2AnswerabilityEncoder()
    model = answerability.create_answerability(encoder)
    vector = encoder.query("вопрос").tolist()
    assert model.encoder is encoder
    assert 0 < model.threshold < 1
    assert 0 <= model.score("вопрос", 1.0, vector, encoder.identity) <= 1


class RecordingEncoder:
    identity = "user2-fixture"
    dimension = 2

    def __init__(self) -> None:
        self.queries: list[str] = []

    def passages(self, texts: list[str]) -> Vectors:
        return np.tile(np.array([1.0, 0.0], dtype=np.float32), (len(texts), 1))

    def query(self, text: str) -> Vectors:
        self.queries.append(text)
        return np.array([1.0, 0.0], dtype=np.float32)


def test_app_uses_user2_index_from_configuration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    encoder = RecordingEncoder()
    index_path = tmp_path / "user2.npz"
    assert build_index(DEFAULT_SOURCE, index_path, encoder) == 97
    monkeypatch.setattr(config, "User2Encoder", lambda: encoder)
    monkeypatch.setenv("AGENT_RETRIEVAL_MODEL", "user2")
    monkeypatch.delenv("AGENT_RETRIEVAL_INDEX", raising=False)
    monkeypatch.setitem(config.INDEX_PATHS, "user2", index_path)
    monkeypatch.setenv("AGENT_RETRIEVAL_VERSION", "1.0")
    monkeypatch.setenv("AGENT_GROUNDING", "0")
    with TestClient(create_app(tmp_path / "api.db")) as client:
        response = client.post(
            "/v1/messages",
            json={
                "text": "Что такое СБП?",
                "channel": "web_chat",
                "client_id": "test-client",
                "attachments_meta": [],
                "timestamp": "2026-12-16T12:00:00+03:00",
            },
        )
        assert response.status_code == 201
        assert encoder.queries == ["Что такое СБП?"]
