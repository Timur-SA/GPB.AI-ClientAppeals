import json
from contextlib import closing
from pathlib import Path
from uuid import UUID

from pipeline.DataModels import AgentState, TraceEvent
from pipeline.storage import connect_database
from pydantic import BaseModel


class TraceRecord(BaseModel):
    request_id: UUID
    thread_id: UUID
    decision: str
    reasons: list[str]
    trace: list[TraceEvent]


class TraceRepository:
    def __init__(self, path: Path) -> None:
        self.path = path

    def initialize(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(connect_database(self.path)) as connection, connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS request_traces (
                    request_id TEXT PRIMARY KEY,
                    thread_id TEXT NOT NULL,
                    decision TEXT NOT NULL,
                    reasons_json TEXT NOT NULL,
                    trace_json TEXT NOT NULL
                )
                """
            )

    def save(self, state: AgentState) -> None:
        if state.thread_id is None:
            raise ValueError("cannot persist a trace without thread_id")
        with closing(connect_database(self.path)) as connection, connection:
            connection.execute(
                """
                INSERT OR REPLACE INTO request_traces (
                    request_id, thread_id, decision, reasons_json, trace_json
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (
                    state.request_id,
                    str(state.thread_id),
                    state.decision,
                    json.dumps(state.reasons, ensure_ascii=False),
                    json.dumps(
                        [event.model_dump(mode="json") for event in state.trace],
                        ensure_ascii=False,
                    ),
                ),
            )

    def get(self, request_id: UUID) -> TraceRecord | None:
        with closing(connect_database(self.path)) as connection:
            row = connection.execute(
                """
                SELECT request_id, thread_id, decision, reasons_json, trace_json
                FROM request_traces WHERE request_id = ?
                """,
                (str(request_id),),
            ).fetchone()
        if row is None:
            return None

        stored_id, thread_id, decision, reasons, trace = row
        return TraceRecord(
            request_id=UUID(stored_id),
            thread_id=UUID(thread_id),
            decision=decision,
            reasons=json.loads(reasons),
            trace=json.loads(trace),
        )
