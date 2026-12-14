import hashlib
import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from pathlib import Path
from uuid import UUID

from pipeline.DataModels import (
    AgentState,
    Classification,
    ClientSegment,
    SafetyVerdict,
    Stage,
    TraceEvent,
)
from pydantic import BaseModel


class RequestConflict(Exception):
    pass


class Checkpoint(BaseModel):
    thread_id: UUID
    next_stage: Stage | None
    trace: list[TraceEvent]
    classification: Classification | None
    client_segment: ClientSegment | None
    crm_degraded: bool
    safety: SafetyVerdict | None
    has_sensitive_data: bool
    intake_degraded: bool
    decision: str
    reasons: list[str]
    ticket_id: UUID | None
    ticket_queue: str | None

    @classmethod
    def capture(cls, state: AgentState, next_stage: Stage | None) -> "Checkpoint":
        assert state.thread_id is not None
        return cls(
            thread_id=state.thread_id,
            next_stage=next_stage,
            trace=state.trace,
            classification=state.classification,
            client_segment=state.crm_context.client_segment if state.crm_context else None,
            crm_degraded=state.crm_degraded,
            safety=state.safety,
            has_sensitive_data=state.has_sensitive_data,
            intake_degraded=state.intake_degraded,
            decision=state.decision,
            reasons=state.reasons,
            ticket_id=state.ticket_id,
            ticket_queue=state.ticket_queue,
        )


class Sessions:
    def __init__(self, database_path: Path) -> None:
        self.path = database_path
        self.lock_path = database_path.parent / (database_path.name + ".locks")

    def initialize(self) -> None:
        self.lock_path.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path)) as connection, connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS intake_sessions (
                    request_id TEXT PRIMARY KEY,
                    fingerprint TEXT NOT NULL,
                    checkpoint TEXT,
                    finished INTEGER NOT NULL DEFAULT 0
                )
                """
            )

    @contextmanager
    def lock(self, request_id: UUID) -> Iterator[None]:
        # Separate databases avoid holding the application DB write lock during CRM and inference.
        shard = hashlib.sha256(request_id.bytes).hexdigest()[:2]
        with closing(sqlite3.connect(self.lock_path / shard, timeout=60)) as connection:
            connection.execute("BEGIN IMMEDIATE")
            try:
                yield
            finally:
                connection.rollback()

    def open(self, request_id: UUID, fingerprint: str) -> tuple[Checkpoint | None, bool]:
        with closing(sqlite3.connect(self.path)) as connection, connection:
            connection.execute(
                "INSERT OR IGNORE INTO intake_sessions (request_id, fingerprint) VALUES (?, ?)",
                (str(request_id), fingerprint),
            )
            stored, data, finished = connection.execute(
                "SELECT fingerprint, checkpoint, finished FROM intake_sessions WHERE request_id = ?",
                (str(request_id),),
            ).fetchone()
        if stored != fingerprint:
            raise RequestConflict
        return (Checkpoint.model_validate_json(data) if data else None), bool(finished)

    def save(self, state: AgentState, next_stage: Stage | None) -> None:
        data = Checkpoint.capture(state, next_stage).model_dump_json()
        with closing(sqlite3.connect(self.path)) as connection, connection:
            connection.execute(
                "UPDATE intake_sessions SET checkpoint = ? WHERE request_id = ?",
                (data, state.request_id),
            )

    def finish(self, request_id: str) -> None:
        with closing(sqlite3.connect(self.path)) as connection, connection:
            connection.execute(
                "UPDATE intake_sessions SET finished = 1 WHERE request_id = ?", (request_id,)
            )

