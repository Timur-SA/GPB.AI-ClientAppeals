"""Чтение JSONL в формате scripts.generate_card_chunks."""

import os
from datetime import date as Date
from pathlib import Path
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, HttpUrl, ValidationError

NonBlank = Annotated[str, Field(min_length=1)]
CORPUS_DIR = Path(
    os.environ.get("AGENT_CORPUS_DIR", Path(__file__).resolve().parents[2] / "data/rag")
)
DEFAULT_SOURCE = CORPUS_DIR / "gpb45_all_chunks.jsonl"


class Chunk(BaseModel):
    model_config = ConfigDict(frozen=True, str_strip_whitespace=True)

    chunk_id: NonBlank
    product: NonBlank
    version: NonBlank
    date: Date
    section: NonBlank
    source_url: HttpUrl
    text: NonBlank


class SearchResult(BaseModel):
    chunk: Chunk
    score: float
    bm25_score: float
    dense_score: float
    reranker_score: float | None = None
    answerability_score: float | None = None
    constraints_satisfied: bool | None = None


def load_chunks(path: Path) -> list[Chunk]:
    chunks: list[Chunk] = []
    seen: set[str] = set()
    with path.open(encoding="utf-8-sig") as source:
        for line_number, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                chunk = Chunk.model_validate_json(line)
            except ValidationError as error:
                issue = error.errors(include_input=False)[0]
                raise ValueError(f"{path}:{line_number}: {issue['loc']} {issue['msg']}") from error
            if chunk.chunk_id in seen:
                raise ValueError(f"{path}:{line_number}: повтор chunk_id {chunk.chunk_id}")
            seen.add(chunk.chunk_id)
            chunks.append(chunk)
    if not chunks:
        raise ValueError(f"{path}: нет фрагментов для индексации")
    return chunks
