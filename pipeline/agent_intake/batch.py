"""CSV and JSONL batch intake with isolated per-row validation."""

from __future__ import annotations

import csv
import io
import json
from datetime import UTC, datetime
from typing import Literal
from uuid import NAMESPACE_URL, UUID, uuid5

from pipeline.DataModels import Complexity, Priority
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .batch_profiles import BatchProfiles
from .history import ThreadNotFound
from .replies import client_reply
from .schemas import IncomingMessage
from .service import IntakeService
from .sessions import RequestConflict

MAX_BATCH_RECORDS = 500
MAX_BATCH_CHARACTERS = 1_000_000


class BatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    format: Literal["csv", "jsonl"]
    content: str = Field(max_length=MAX_BATCH_CHARACTERS, repr=False)


class BatchItemResult(BaseModel):
    line: int
    status: Literal["accepted", "rejected"]
    request_id: str | None = None
    internal_request_id: UUID | None = None
    category: str | None = None
    subcategory: str | None = None
    complexity: Complexity | None = None
    priority: Priority | None = None
    reply: str | None = None
    escalation_reason: str | None = None
    thread_id: UUID | None = None
    decision: str | None = None
    ticket_status: str | None = Field(default=None, exclude_if=lambda value: value is None)
    delivery_status: str | None = Field(default=None, exclude_if=lambda value: value is None)
    reasons: list[str] = Field(default_factory=list)
    error: str | None = None
    clarification: str | None = Field(default=None, exclude_if=lambda value: value is None)


class BatchResponse(BaseModel):
    total: int
    accepted: int
    rejected: int
    items: list[BatchItemResult]


class BatchProcessor:
    def __init__(self, intake: IntakeService, profiles: BatchProfiles | None = None) -> None:
        self.intake = intake
        self.profiles = profiles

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
        reader = csv.DictReader(io.StringIO(content.removeprefix("\ufeff"), newline=""))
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
            for key in ("thread_id", "request_id"):
                if data.get(key) == "":
                    data.pop(key, None)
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
        source_id = data.get("request_id")
        if "created_at" in data and "timestamp" not in data:
            # Historic labels and replies are ground truth, not classifier input.
            timestamp = data["created_at"]
            data = {
                key: data[key]
                for key in (
                    "text",
                    "channel",
                    "client_id",
                    "attachments_meta",
                    "thread_id",
                    "request_id",
                )
                if key in data
            }
            if isinstance(timestamp, str):
                try:
                    parsed = datetime.fromisoformat(timestamp)
                except ValueError:
                    pass  # Pydantic reports malformed timestamps on the individual row.
                else:
                    timestamp = parsed.replace(tzinfo=UTC) if parsed.tzinfo is None else parsed
            data["timestamp"] = timestamp
            data.setdefault("attachments_meta", [])
        if isinstance(source_id, str) and source_id.strip():
            try:
                UUID(source_id)
            except ValueError:
                client_id = data.get("client_id")
                if isinstance(client_id, str):
                    identity = json.dumps([client_id, source_id], separators=(",", ":"))
                    data["request_id"] = uuid5(
                        NAMESPACE_URL, f"gpb-ai-clientappeals:dataset:{identity}"
                    )
        try:
            message = IncomingMessage.model_validate(data)
        except ValidationError as error:
            fields = sorted(
                {".".join(str(part) for part in item["loc"]) for item in error.errors()}
            )
            return BatchItemResult(
                line=line,
                status="rejected",
                request_id=source_id if isinstance(source_id, str) else None,
                error=f"Invalid fields: {', '.join(fields)}" if fields else "Invalid record",
            )
        try:
            profile = (
                self.profiles.get(source_id, message.client_id)
                if self.profiles is not None and isinstance(source_id, str)
                else None
            )
            if self.profiles is not None and profile is None:
                return BatchItemResult(
                    line=line,
                    status="rejected",
                    request_id=source_id if isinstance(source_id, str) else None,
                    error="Trusted profile not found for request and client",
                )
            state = self.intake.accept(message, batch_profile=profile, inline=True)
        except (ThreadNotFound, RequestConflict) as error:
            detail = (
                "Thread not found" if isinstance(error, ThreadNotFound) else "Request ID conflict"
            )
            return BatchItemResult(
                line=line,
                status="rejected",
                request_id=source_id if isinstance(source_id, str) else None,
                error=detail,
            )
        # accept() deliberately replays the original receipt. A manual handoff
        # can since have reopened the ticket. Export a single current snapshot
        # without modifying that receipt or attempting to send the answer again.
        delivery = "sent" if state.reply_sent else "not_sent"
        if self.intake.traces is not None:
            outcome = self.intake.traces.outcome(UUID(state.request_id))
            if outcome is None:
                return BatchItemResult(
                    line=line,
                    status="rejected",
                    request_id=state.request_id,
                    error="Missing persisted outcome",
                )
            delivery = outcome["delivery_status"] or "not_sent"
            decision = outcome["decision"]
            reasons = state.reasons
            if decision != state.decision:
                reasons = [outcome["first_blocking_gate"] or "delivery_incomplete"]
            state = state.model_copy(
                update={
                    "decision": decision,
                    "reasons": reasons,
                    "ticket_status": outcome["ticket_status"],
                    "reply_sent": decision == "auto" and delivery == "sent",
                }
            )
        classification = state.classification
        cause = state.reasons[0] if state.decision == "escalated" else None
        return BatchItemResult(
            line=line,
            status="accepted",
            request_id=source_id if isinstance(source_id, str) else state.request_id,
            internal_request_id=UUID(state.request_id),
            category=classification.category if classification else "other",
            subcategory=classification.subcategory if classification else None,
            complexity=classification.complexity if classification else Complexity.ESCALATION,
            priority=classification.priority if classification else Priority.HIGH,
            reply=client_reply(state),
            escalation_reason=cause,
            thread_id=state.thread_id,
            decision=state.decision,
            ticket_status=state.ticket_status,
            delivery_status=delivery,
            reasons=state.reasons,
            clarification=state.clarification,
        )


class BatchTooLarge(Exception):
    pass
