"""CSV and JSONL batch intake with isolated per-row validation."""

from __future__ import annotations

import csv
import io
import json
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .history import ThreadNotFound
from .schemas import IncomingMessage
from .service import IntakeService

MAX_BATCH_RECORDS = 500


class BatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    format: Literal["csv", "jsonl"]
    content: str = Field(max_length=1_000_000, repr=False)


class BatchItemResult(BaseModel):
    line: int
    status: Literal["accepted", "rejected"]
    request_id: UUID | None = None
    thread_id: UUID | None = None
    decision: str | None = None
    reasons: list[str] = Field(default_factory=list)
    error: str | None = None
    clarification: str | None = Field(default=None, exclude_if=lambda value: value is None)


class BatchResponse(BaseModel):
    total: int
    accepted: int
    rejected: int
    items: list[BatchItemResult]


class BatchProcessor:
    def __init__(self, intake: IntakeService) -> None:
        self.intake = intake

    def process(self, request: BatchRequest) -> BatchResponse:
        rows = (
            self._csv_rows(request.content)
            if request.format == "csv"
            else self._jsonl_rows(request.content)
        )
        if len(rows) > MAX_BATCH_RECORDS:
            raise BatchTooLarge

        results = [self._process_row(line, data) for line, data in rows]
        accepted = sum(result.status == "accepted" for result in results)
        return BatchResponse(
            total=len(results), accepted=accepted, rejected=len(results) - accepted, items=results
        )

    @staticmethod
    def _csv_rows(content: str) -> list[tuple[int, object]]:
        reader = csv.DictReader(io.StringIO(content, newline=""))
        if reader.fieldnames is None:
            return [(1, None)]
        rows: list[tuple[int, object]] = []
        for line, row in enumerate(reader, start=2):
            if row is None:
                rows.append((line, None))
                continue
            data: dict[str, object] = dict(row)
            attachments = data.get("attachments_meta")
            if isinstance(attachments, str):
                try:
                    data["attachments_meta"] = json.loads(attachments) if attachments else []
                except json.JSONDecodeError:
                    data["attachments_meta"] = attachments
            thread_id = data.get("thread_id")
            if thread_id == "":
                data.pop("thread_id", None)
            rows.append((line, data))
            if len(rows) > MAX_BATCH_RECORDS:
                break
        return rows

    @staticmethod
    def _jsonl_rows(content: str) -> list[tuple[int, object]]:
        rows: list[tuple[int, object]] = []
        for line, raw in enumerate(content.splitlines(), start=1):
            if not raw.strip():
                continue
            try:
                rows.append((line, json.loads(raw)))
            except json.JSONDecodeError:
                rows.append((line, None))
            if len(rows) > MAX_BATCH_RECORDS:
                break
        return rows

    def _process_row(self, line: int, data: object) -> BatchItemResult:
        if not isinstance(data, dict):
            return BatchItemResult(line=line, status="rejected", error="Invalid record format")
        try:
            message = IncomingMessage.model_validate(data)
        except ValidationError as error:
            fields = sorted(
                {".".join(str(part) for part in item["loc"]) for item in error.errors()}
            )
            return BatchItemResult(
                line=line,
                status="rejected",
                error=f"Invalid fields: {', '.join(fields)}" if fields else "Invalid record",
            )
        try:
            state = self.intake.accept(message)
        except ThreadNotFound:
            return BatchItemResult(line=line, status="rejected", error="Thread not found")
        return BatchItemResult(
            line=line,
            status="accepted",
            request_id=UUID(state.request_id),
            thread_id=state.thread_id,
            decision=state.decision,
            reasons=state.reasons,
            clarification=state.clarification,
        )


class BatchTooLarge(Exception):
    pass
