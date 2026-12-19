import json
from pathlib import Path

import numpy as np
import pytest
from pipeline.retrieval.bm25 import BM25
from pipeline.retrieval.chunks import load_chunks
from pipeline.retrieval.dense import Vectors
from pipeline.retrieval.index import HybridSearch, build_index, combine_scores


class FixtureEncoder:
    """Маленькие векторы с известным порядком сходства, без доступа к сети."""

    identity = "fixture-v1"
    dimension = 2

    def passages(self, texts: list[str]) -> Vectors:
        return np.array([[1, 0], [0.8, 0.6], [0, 1]], dtype=np.float32)

    def query(self, text: str) -> Vectors:
        return np.array([1, 0], dtype=np.float32)


@pytest.fixture
def source(tmp_path: Path) -> Path:
    rows = [
        ("a", "cards", "1.0", "Старая редакция"),
        ("b", "cards", "2.0", "Перевыпуск карты"),
        ("c", "credits", "2.0", "Досрочное погашение"),
    ]
    path = tmp_path / "example.jsonl"
    with path.open("w", encoding="utf-8") as file:
        for key, product, version, text in rows:
            row = {
                "chunk_id": key,
                "text": text,
                "product": product,
                "section": f"Раздел {key}",
                "version": version,
                "date": "2026-01-01",
                "source_url": f"https://example.org/{key}",
            }
            print(json.dumps(row, ensure_ascii=False), file=file)
    return path


@pytest.fixture
def index_path(source: Path, tmp_path: Path) -> Path:
    path = tmp_path / "index.npz"
    assert build_index(source, path, FixtureEncoder()) == 3
    return path


def test_bm25_matches_terms_and_respects_candidates() -> None:
    index = BM25(["СБП счёт", "СБП кредит", "Карта"])
    scores = index.scores("сбп счет", {0, 1, 2})
    assert scores[0] > scores[1] > 0
    assert 2 not in scores
    assert index.scores("СБП", {1}) == {1: scores[1]}
    assert index.scores("ипотека", {0, 1, 2}) == {}


def test_fusion_normalizes_scores_and_prioritizes_meaning() -> None:
    scores = combine_scores({0: 0.9, 1: 0.6, 2: 0.3}, {1: 800, 9: 9999}, {1: 400, 2: 100})
    assert scores == pytest.approx({0: 0.8, 1: 0.6, 2: 0.025})
    assert combine_scores({0: 0.5}, {}, {}) == {0: 0.0}


def test_result_preserves_source_and_both_scores(source: Path, index_path: Path) -> None:
    engine = HybridSearch(source, index_path, FixtureEncoder())
    (result,) = engine.search("перевыпуск", top_k=1)
    assert result.chunk == load_chunks(source)[1]
    assert result.bm25_score > 0
    assert result.dense_score == pytest.approx(0.8)
    assert result.score == pytest.approx(0.84)
    assert engine.search("нет совпадений")[0].chunk.chunk_id == "a"


def test_typo_can_break_semantic_tie_without_exact_words(source: Path, index_path: Path) -> None:
    engine = HybridSearch(source, index_path, FixtureEncoder())
    engine.vectors[0] = engine.vectors[1]
    (result,) = engine.search("перивыпуск", top_k=1)
    assert result.chunk.chunk_id == "b"
    assert result.bm25_score == 0


def test_filters_apply_before_top_k(source: Path, index_path: Path) -> None:
    engine = HybridSearch(source, index_path, FixtureEncoder())
    results = engine.search("старая", product="cards", version="2.0", top_k=1)
    assert [item.chunk.chunk_id for item in results] == ["b"]
    assert engine.search("редакция", product="credits", version="1.0") == []
    assert engine.search("карта", product="deposits") == []
    assert engine.search("карта", version="2") == []
    assert len(engine.search("карта", version="2.0", top_k=100)) == 2
    assert engine.search("карта", product=frozenset()) == []
    selected = engine.search("карта", product=frozenset({"cards", "credits"}), version="2.0")
    assert {hit.chunk.chunk_id for hit in selected} == {"b", "c"}


def test_larger_page_keeps_existing_results(source: Path, tmp_path: Path) -> None:
    class TiedEncoder(FixtureEncoder):
        def passages(self, texts: list[str]) -> Vectors:
            return np.tile(self.query(""), (len(texts), 1))

    template = json.loads(source.read_text(encoding="utf-8").splitlines()[0])
    with source.open("w", encoding="utf-8") as file:
        for i in range(25):
            text = "кредит" if i == 24 else "вклад"
            print(json.dumps({**template, "chunk_id": str(i), "text": text}), file=file)
    path = tmp_path / "index.npz"
    encoder = TiedEncoder()
    build_index(source, path, encoder)
    engine = HybridSearch(source, path, encoder)
    assert engine.search("кредит", top_k=10) == engine.search("кредит", top_k=25)[:10]


@pytest.mark.parametrize(("query", "k"), [("", 1), ("  ", 2), ("?!", 1), ("вклад", 0)])
def test_invalid_query(source: Path, index_path: Path, query: str, k: int) -> None:
    engine = HybridSearch(source, index_path, FixtureEncoder())
    with pytest.raises(ValueError):
        engine.search(query, top_k=k)


@pytest.mark.parametrize("line", ["", "{}", "{broken", "duplicate"])
def test_bad_input(source: Path, line: str) -> None:
    first = source.read_text(encoding="utf-8").splitlines()[0]
    if line == "duplicate":
        line = first + "\n" + first
    source.write_text(line, encoding="utf-8")
    with pytest.raises(ValueError):
        load_chunks(source)


def test_stale_index_requires_rebuild(source: Path, index_path: Path) -> None:
    encoder = FixtureEncoder()
    encoder.identity = "fixture-v2"
    with pytest.raises(ValueError, match="Пересоберите"):
        HybridSearch(source, index_path, encoder)
    source.write_text(
        source.read_text(encoding="utf-8").replace("Старая", "Первая"),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Пересоберите"):
        HybridSearch(source, index_path, FixtureEncoder())
    build_index(source, index_path, encoder)
    assert HybridSearch(source, index_path, encoder).search("Первая")[0].chunk.chunk_id == "a"


def test_failed_build_preserves_previous_index(
    source: Path, index_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail_write(path: Path, **kwargs: object) -> None:
        path.write_bytes(b"partial")
        raise OSError("disk full")

    monkeypatch.setattr(np, "savez", fail_write)
    with pytest.raises(OSError, match="disk full"):
        build_index(source, index_path, FixtureEncoder())
    assert HybridSearch(source, index_path, FixtureEncoder()).search("карта")


def test_corrupt_index(source: Path, index_path: Path) -> None:
    index_path.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="Повреждён"):
        HybridSearch(source, index_path, FixtureEncoder())


@pytest.mark.parametrize("value", [0.0, float("nan"), float("inf")])
def test_invalid_vectors_are_rejected(source: Path, index_path: Path, value: float) -> None:
    with np.load(index_path, allow_pickle=False) as index:
        fingerprint = index["fingerprint"]
        vectors = index["vectors"]
    vectors[0, 0] = value
    np.savez(index_path, fingerprint=fingerprint, vectors=vectors)
    with pytest.raises(ValueError, match="нормированные"):
        HybridSearch(source, index_path, FixtureEncoder())


def test_build_protects_source_file(source: Path) -> None:
    original = source.read_bytes()
    with pytest.raises(ValueError, match="должны различаться"):
        build_index(source, source, FixtureEncoder())
    assert source.read_bytes() == original
