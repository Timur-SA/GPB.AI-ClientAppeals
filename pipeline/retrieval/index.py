"""Подготовка индекса и поиск по локальному набору документов."""

import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile

import numpy as np

from .bm25 import BM25, tokenize_trigrams
from .chunks import Chunk, SearchResult
from .dense import Encoder, Vectors
from .handbook import indexed_chunks


def index_fingerprint(chunks: list[Chunk], encoder_identity: str) -> str:
    """Hash pinned encoder revision together with the ordered chunk payloads."""
    digest = hashlib.sha256(encoder_identity.encode())
    for chunk in chunks:
        digest.update(b"\n")
        digest.update(chunk.model_dump_json().encode())
    return digest.hexdigest()


def _fingerprint(chunks: list[Chunk], encoder: Encoder) -> str:
    return index_fingerprint(chunks, encoder.identity)


def read_index_metadata(path: Path) -> dict[str, object]:
    """Read index metadata without loading model weights."""
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    try:
        with np.load(path, allow_pickle=False) as saved:
            fingerprint = str(saved["fingerprint"].item())
            vectors = saved["vectors"]
    except (BadZipFile, KeyError, ValueError, EOFError, TypeError) as error:
        raise ValueError("Повреждён индекс. Пересоберите его.") from error
    return {
        "sha256": digest,
        "fingerprint": fingerprint,
        "rows": int(vectors.shape[0]),
        "dimension": int(vectors.shape[1]) if vectors.ndim == 2 else None,
        "dtype": str(vectors.dtype),
    }


def _validate_vectors(vectors: Vectors, rows: int, dimension: int) -> None:
    if vectors.dtype != np.float32 or vectors.shape != (rows, dimension):
        raise ValueError("Неверная размерность или тип векторов")
    if not np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-5):
        raise ValueError("Ожидались нормированные векторы")


def build_index(source: Path, destination: Path, encoder: Encoder) -> int:
    if source.resolve() == destination.resolve():
        raise ValueError("Пути исходных данных и индекса должны различаться")
    chunks = indexed_chunks(source)
    vectors = encoder.passages([chunk.text for chunk in chunks])
    _validate_vectors(vectors, len(chunks), encoder.dimension)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temp:
        staged = Path(temp) / "index.npz"
        np.savez(staged, fingerprint=_fingerprint(chunks, encoder), vectors=vectors)
        staged.replace(destination)
    return len(chunks)


def normalize_scores(scores: dict[int, float]) -> dict[int, float]:
    if not scores:
        return {}
    low, high = min(scores.values()), max(scores.values())
    if low == high:
        return dict.fromkeys(scores, 0.0)
    return {i: (score - low) / (high - low) for i, score in scores.items()}


def combine_scores(
    dense: dict[int, float], words: dict[int, float], trigrams: dict[int, float]
) -> dict[int, float]:
    """Привести оценки к одной шкале среди кандидатов и сложить с весами."""
    semantic = normalize_scores(dense)
    lexical = normalize_scores({i: words.get(i, 0.0) for i in dense})
    spelling = normalize_scores({i: trigrams.get(i, 0.0) for i in dense})
    return {i: 0.8 * semantic[i] + 0.1 * lexical[i] + 0.1 * spelling[i] for i in dense}


class HybridSearch:
    """Поиск по точным значениям product и version из GPB-45.

    Фильтры необязательны. При отсутствии совпадений по указанным фильтрам
    возвращается пустой список. Итоговый балл задаёт порядок выдачи.
    """

    def __init__(self, source: Path, index_path: Path, encoder: Encoder) -> None:
        self.encoder = encoder
        self.chunks = indexed_chunks(source)
        try:
            with np.load(index_path, allow_pickle=False) as saved:
                fingerprint = saved["fingerprint"].item()
                self.vectors = saved["vectors"]
        except (BadZipFile, KeyError, ValueError, EOFError, TypeError) as error:
            raise ValueError("Повреждён индекс. Пересоберите его.") from error
        if fingerprint != _fingerprint(self.chunks, encoder):
            raise ValueError("Документы или модель изменились. Пересоберите индекс.")
        _validate_vectors(self.vectors, len(self.chunks), encoder.dimension)
        # Небольшой лексический индекс строится один раз при загрузке документов.
        texts = [chunk.text for chunk in self.chunks]
        self.lexical = BM25(texts)
        self.trigrams = BM25(texts, tokenizer=tokenize_trigrams)

    def search(
        self,
        query: str,
        *,
        product: str | frozenset[str] | None = None,
        version: str | None = None,
        top_k: int = 3,
        chunk_ids: frozenset[str] | None = None,
    ) -> list[SearchResult]:
        hits, _ = self.search_with_vector(
            query, product=product, version=version, top_k=top_k, chunk_ids=chunk_ids
        )
        return hits

    def search_with_vector(
        self,
        query: str,
        *,
        product: str | frozenset[str] | None = None,
        version: str | None = None,
        top_k: int = 3,
        chunk_ids: frozenset[str] | None = None,
    ) -> tuple[list[SearchResult], Vectors | None]:
        query = query.strip()
        if not query or not any(char.isalnum() for char in query):
            raise ValueError("Укажите поисковый запрос")
        if top_k < 1:
            raise ValueError("top_k должен быть положительным")

        products = frozenset({product}) if isinstance(product, str) else product
        candidates = [
            index
            for index, chunk in enumerate(self.chunks)
            if ("~" not in chunk.chunk_id or (chunk_ids and chunk.chunk_id in chunk_ids))
            and (products is None or chunk.product in products)
            and (version is None or chunk.version == version)
            and (chunk_ids is None or chunk.chunk_id in chunk_ids)
        ]
        if not candidates:
            return [], None

        candidate_set = set(candidates)
        lexical = self.lexical.scores(query, candidate_set)
        trigrams = self.trigrams.scores(query, candidate_set)
        query_vector = self.encoder.query(query)
        _validate_vectors(query_vector[np.newaxis, :], 1, self.encoder.dimension)
        similarities = self.vectors[candidates] @ query_vector
        dense = dict(zip(candidates, similarities.tolist(), strict=True))

        # На небольшом корпусе ранжируем всех кандидатов. Увеличение top_k
        # не должно менять порядок уже показанных результатов.
        fused = combine_scores(dense, lexical, trigrams)
        best = sorted(fused, key=fused.__getitem__, reverse=True)[:top_k]
        return [
            SearchResult(
                chunk=self.chunks[index],
                score=fused[index],
                bm25_score=lexical.get(index, 0.0),
                dense_score=dense[index],
            )
            for index in best
        ], query_vector
