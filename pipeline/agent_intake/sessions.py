import hashlib
import sqlite3
from collections.abc import Generator
from contextlib import closing, contextmanager
from pathlib import Path
from typing import Literal
from uuid import UUID

from pipeline.answers import VerifiedAnswer
from pipeline.DataModels import (
    AgentState,
    Classification,
    ClientSegment,
    IntentResult,
    SafetyVerdict,
    Stage,
    TraceEvent,
)
from pipeline.retrieval.chunks import SearchResult
from pipeline.storage import connect_database
from pydantic import BaseModel, Field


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
    ticket_status: str | None = None
    resolved_question: str | None = None
    grounding: Literal["supported", "clarify", "unsupported"] | None = None
    clarification: str | None = None
    evidence_excerpt: str | None = None
    answer: VerifiedAnswer | None = None
    reply_verified: bool = False
    reply_sent: bool = False
    cache_hit: bool = False
    cache_layer: str | None = None
    retrieved_chunks: list[SearchResult] = Field(default_factory=list)
    intents: list[IntentResult] = Field(default_factory=list)

    @classmethod
    def capture(cls, state: AgentState, next_stage: Stage | None) -> Checkpoint:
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
            ticket_status=state.ticket_status,
            resolved_question=state.resolved_question,
            grounding=state.grounding,
            clarification=state.clarification,
            evidence_excerpt=state.evidence_excerpt,
            answer=state.answer,
            reply_verified=state.reply_verified,
            reply_sent=state.reply_sent,
            cache_hit=state.cache_hit,
            cache_layer=state.cache_layer,
            retrieved_chunks=state.retrieved_chunks,
            intents=state.intents,
        )


class Sessions:
    def __init__(self, database_path: Path) -> None:
        self.path = database_path
        self.lock_path = database_path.parent / (database_path.name + ".locks")

    def initialize(self) -> None:
        self.lock_path.mkdir(parents=True, exist_ok=True)
        with closing(connect_database(self.path)) as connection, connection:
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
    def lock(self, request_id: UUID) -> Generator[None]:
        # Separate databases avoid holding the application DB write lock during CRM and inference.
        shard = hashlib.sha256(request_id.bytes).hexdigest()[:2]
        with closing(sqlite3.connect(self.lock_path / shard, timeout=60)) as connection:
            connection.execute("BEGIN IMMEDIATE")
            try:
                yield
            finally:
                connection.rollback()

    def exists(self, request_id: UUID) -> bool:
        with closing(connect_database(self.path)) as connection:
            return (
                connection.execute(
                    "SELECT 1 FROM intake_sessions WHERE request_id = ?", (str(request_id),)
                ).fetchone()
                is not None
            )

    def open(
        self, request_id: UUID, client_id: str, fingerprint: str, *, existing_only: bool = False
    ) -> tuple[Checkpoint | None, bool]:
        key = (str(request_id),)
        with closing(connect_database(self.path)) as connection, connection:
            session = connection.execute(
                "SELECT fingerprint, checkpoint, finished FROM intake_sessions WHERE request_id = ?",
                key,
            ).fetchone()
            message = connection.execute(
                "SELECT threads.client_id FROM messages JOIN threads USING (thread_id) "
                "WHERE messages.request_id = ?",
                key,
            ).fetchone()
            ticket = connection.execute(
                "SELECT client_id FROM tickets WHERE request_id = ?", key
            ).fetchone()

            # Records from before sessions have no fingerprint that can verify a retry.
            if message is not None and (session is None or message[0] != client_id):
                raise RequestConflict
            if ticket is not None and ticket[0] != client_id:
                raise RequestConflict
            if session is None:
                if existing_only:
                    raise RequestConflict
                connection.execute(
                    "INSERT INTO intake_sessions (request_id, fingerprint) VALUES (?, ?)",
                    (str(request_id), fingerprint),
                )
                return None, False

        stored, data, finished = session
        if stored != fingerprint:
            raise RequestConflict
        return (Checkpoint.model_validate_json(data) if data else None), bool(finished)

    def save(self, state: AgentState, next_stage: Stage | None) -> None:
        data = Checkpoint.capture(state, next_stage).model_dump_json()
        with closing(connect_database(self.path)) as connection, connection:
            connection.execute(
                "UPDATE intake_sessions SET checkpoint = ? WHERE request_id = ?",
                (data, state.request_id),
            )

    def finish(self, request_id: str) -> None:
        with closing(connect_database(self.path)) as connection, connection:
            connection.execute(
                "UPDATE intake_sessions SET finished = 1 WHERE request_id = ?", (request_id,)
            )
