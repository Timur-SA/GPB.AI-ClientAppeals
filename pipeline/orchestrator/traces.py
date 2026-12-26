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

    def outcome(self, request_id: UUID) -> dict[str, str | None] | None:
        """Read delivery and closure atomically, independent of the initial trace."""
        with closing(connect_database(self.path)) as connection:
            row = connection.execute(
                """
                SELECT r.decision, t.status, s.status, j.status, t.queue, o.request_id, t.handoff_source,
                       json_extract(r.trace_json, '$[#-1].details.faq_diagnostic.faq_id'),
                       json_extract(r.trace_json, '$[#-1].details.faq_diagnostic.first_blocking_gate')
                FROM request_traces r
                LEFT JOIN tickets t USING(request_id)
                LEFT JOIN sent_replies s USING(request_id)
                LEFT JOIN llm_jobs j USING(request_id)
                LEFT JOIN operator_replies o USING(request_id)
                WHERE r.request_id = ?
                """,
                (str(request_id),),
            ).fetchone()
        if row is None:
            return None
        decision, ticket, delivery, job, queue, operator, source, faq_id, gate = row
        if queue == "human_review":
            if source == "manual_escalation" or (source is None and decision != "escalated"):
                gate = "manual_escalation"
            decision = "escalated"
        elif source == "manual_route" and (job == "cancelled" or decision != "l2"):
            decision, gate = "l2", "manual_route"
        elif job == "cancelled":
            decision, gate = "l2", "delivery_cancelled"
        elif decision == "auto" and job in {"failed", "rejected"}:
            decision, gate = "l2", f"verification_{job}"
        elif operator and decision != "l2":
            # The graph can have attempted recovery after losing the write
            # race. The committed operator reply determines the final route.
            decision, gate = "l2", "operator_reply"
        elif decision == "auto":
            if ticket == "queued":
                decision, gate = "pending", "pending_delivery"
            elif ticket != "auto-resolved" or delivery != "sent":
                decision, gate = "l2", "delivery_incomplete"
            else:
                gate = None
        return {
            "request_id": str(request_id),
            "decision": decision,
            "ticket_status": ticket,
            "delivery_status": delivery,
            "job_status": job,
            "faq_id": faq_id,
            "first_blocking_gate": gate,
        }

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
