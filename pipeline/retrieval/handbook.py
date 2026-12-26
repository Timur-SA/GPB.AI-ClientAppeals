"""Typed extractive views of the seven case documents. No live web content."""

from datetime import UTC, date, datetime
from enum import StrEnum
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from .chunks import DEFAULT_SOURCE, Chunk, load_chunks

CATALOG = Path(__file__).with_name("knowledge.json")


class Need(StrEnum):
    LIMIT = "limit"
    TRANSFER = "transfer"
    SUPPORT = "support"
    DEVICE = "device"
    CHAT = "chat"
    SMS = "sms"
    LAUNCH = "launch"
    REPORT = "report"
    ALERTS = "alerts"


class Unit(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    key: Need
    source: str
    digest: str
    title: str
    quotes: tuple[str, ...] = Field(min_length=1)

    def materialize(self, parent: Chunk) -> Chunk:
        if (
            parent.chunk_id != self.source
            or parent.version != "1.0"
            or sha256(parent.model_dump_json().encode()).hexdigest() != self.digest
            or any(not q or q not in parent.text for q in self.quotes)
        ):
            raise ValueError(f"Invalid provenance for {self.key}")
        excerpt = " ".join(q.rstrip(".") + "." for q in self.quotes)
        return parent.model_copy(
            update={"chunk_id": self.source + "~" + self.key, "text": self.title + "\n\n" + excerpt}
        )


class Catalog(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    revision: str
    checked: date
    units: tuple[Unit, ...]


def compile_units(catalog: Catalog, originals: list[Chunk]) -> dict[Need, Chunk]:
    docs = {c.chunk_id: c for c in originals}
    if (
        catalog.revision != "3.0"
        or len(catalog.units) != len(Need)
        or {u.key for u in catalog.units} != set(Need)
        or any("~" in k for k in docs)
    ):
        raise ValueError("Conflicting or incomplete FAQ catalog")
    return {u.key: u.materialize(docs[u.source]) for u in catalog.units}


@lru_cache(maxsize=1)
def units() -> dict[Need, Chunk]:
    return compile_units(
        Catalog.model_validate_json(CATALOG.read_bytes()), load_chunks(DEFAULT_SOURCE)
    )


def indexed_chunks(path: Path) -> list[Chunk]:
    original = load_chunks(path)
    if path.resolve() != DEFAULT_SOURCE.resolve():
        return original
    return [
        *original,
        *compile_units(Catalog.model_validate_json(CATALOG.read_bytes()), original).values(),
    ]


def excerpt(chunk: Chunk) -> str | None:
    if "~" not in chunk.chunk_id or chunk.date > datetime.now(UTC).date():
        return None
    for key, known in units().items():
        if known == chunk:
            quote = known.text.split("\n\n", 1)[1]
            if key is Need.DEVICE:
                return "Проверьте условия работы приложения. " + quote
            if key is Need.SUPPORT:
                return "Если ошибка сохраняется, обратитесь за помощью. " + quote
            if key is Need.REPORT:
                return (
                    "Если проблема не исчезнет, обратитесь в официальную поддержку "
                    "вашего приложения. Для диагностики " + quote
                )
            if key is Need.LIMIT:
                return (
                    "Это общий порядок настройки. Он не устанавливает причину отказа и не гарантирует проведение перевода. "
                    + quote
                )
            return quote
    return None
