"""Чтение очереди и ответы оператора для кабинета."""

import json
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal
from uuid import UUID

from pipeline.l2.briefing import STAFF_NOTE
from pipeline.l2.entities import restore_card_masks
from pipeline.storage import connect_database
from pydantic import BaseModel, ConfigDict

from .tickets import NonBlankString, TicketNotFound

# queued — ответ FAQ ещё готовит нейросеть, в архив такому обращению рано.
ACTIVE = "('open', 'queued')"

type Route = Literal["auto", "l2", "hitl"]


class OperatorReplyRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: NonBlankString


class OperatorTicket(BaseModel):
    ticket_id: UUID
    request_id: UUID
    client_id: str
    route: Route
    status: str
    queue: str
    priority: str
    escalation_reason: str | None
    summary: str
    draft: str
    created_at: datetime | None
    text: str
    channel: str | None
    segment: str | None
    crm_degraded: bool
    category: str | None
    complexity: str | None
    attachments: int
    reply: str | None
    answered_at: datetime | None
    llm_status: str | None


class OperatorTickets(BaseModel):
    open_total: int
    archive_total: int
    tickets: list[OperatorTicket]


class OperatorStat(BaseModel):
    created_at: datetime
    route: Route
    open: bool
    escalation_reason: str | None
    answered_at: datetime | None
    draft_kept: bool | None


class ReplyConflict(Exception):
    pass


def _route(queue: str, status: str) -> Route:
    if queue == "human_review":
        return "hitl"
    return "auto" if status in {"auto-resolved", "queued"} else "l2"


class OperatorDesk:
    def __init__(self, path: Path) -> None:
        self.path = path

    def initialize(self) -> None:
        with closing(connect_database(self.path)) as connection, connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS operator_replies (
                    request_id TEXT PRIMARY KEY,
                    text TEXT NOT NULL,
                    sent_at TEXT NOT NULL
                )
                """
            )

    def tickets(
        self, limit: int, *, include_l2: bool = True, client_id: str | None = None
    ) -> OperatorTickets:
        """Очередь и архив: не больше limit записей в каждой части, новые выше."""
        scope = """
            (? IS NULL OR t.client_id = ?)
            AND (? OR (
                COALESCE(r.decision, '') != 'l2'
                AND (t.status IN ('auto-resolved', 'queued') OR t.queue = 'human_review'
                     OR r.decision = 'auto')
            ))
        """
        filters = (client_id, client_id, include_l2)
        with closing(connect_database(self.path)) as connection:
            total, open_total = connection.execute(
                f"""
                SELECT COUNT(*), COUNT(CASE WHEN t.status IN {ACTIVE} THEN 1 END)
                FROM tickets AS t
                LEFT JOIN request_traces AS r ON r.request_id = t.request_id
                WHERE {scope}
                """,
                filters,
            ).fetchone()
            rows = [
                row
                for state in ("IN", "NOT IN")
                for row in connection.execute(
                    f"""
                SELECT t.ticket_id, t.request_id, t.client_id, t.queue, t.status, t.priority,
                    t.escalation_reason, t.summary, t.draft,
                    m.timestamp, m.text_l2, m.l2_mask_map, r.trace_json,
                    COALESCE(o.text, s.text), o.sent_at, j.status
                FROM tickets AS t
                LEFT JOIN messages AS m ON m.request_id = t.request_id
                LEFT JOIN request_traces AS r ON r.request_id = t.request_id
                LEFT JOIN operator_replies AS o ON o.request_id = t.request_id
                LEFT JOIN sent_replies AS s ON s.request_id = t.request_id
                LEFT JOIN llm_jobs AS j ON j.request_id = t.request_id
                WHERE t.status {state} {ACTIVE} AND {scope}
                ORDER BY julianday(COALESCE(o.sent_at, m.timestamp)) DESC, t.rowid DESC
                LIMIT ?
                """,
                    (*filters, limit),
                )
            ]
        return OperatorTickets(
            open_total=open_total,
            archive_total=total - open_total,
            tickets=[self._ticket(row) for row in rows],
        )

    @staticmethod
    def _ticket(row: tuple) -> OperatorTicket:
        (
            ticket_id,
            request_id,
            client_id,
            queue,
            status,
            priority,
            reason,
            summary,
            draft,
            timestamp,
            text,
            mask_map,
            trace,
            reply,
            answered,
            llm_status,
        ) = row
        steps = {event["node"]: event.get("details") or {} for event in json.loads(trace or "[]")}
        intake, crm, topic = (steps.get(key, {}) for key in ("intake", "crm", "classification"))
        return OperatorTicket(
            ticket_id=ticket_id,
            request_id=request_id,
            client_id=client_id,
            route=_route(queue, status),
            status=status,
            queue=queue,
            priority=priority,
            escalation_reason=reason,
            summary=summary,
            draft=draft,
            created_at=timestamp,
            text=restore_card_masks(text, json.loads(mask_map or "{}")) if text else "",
            channel=intake.get("channel"),
            segment=crm.get("segment"),
            crm_degraded=bool(crm.get("degraded")),
            category=topic.get("category"),
            complexity=topic.get("complexity"),
            attachments=intake.get("attachments") or 0,
            reply=reply,
            answered_at=answered,
            llm_status=llm_status,
        )

    def stats(self, days: int) -> list[OperatorStat]:
        with closing(connect_database(self.path)) as connection:
            rows = connection.execute(
                """
                SELECT m.timestamp, t.queue, t.status, t.escalation_reason, t.draft,
                    o.text, o.sent_at
                FROM tickets AS t
                JOIN messages AS m ON m.request_id = t.request_id
                LEFT JOIN operator_replies AS o ON o.request_id = t.request_id
                WHERE julianday(m.timestamp) >= julianday('now', ?)
                """,
                (f"-{days} days",),
            ).fetchall()
        return [
            OperatorStat(
                created_at=created,
                route=(route := _route(queue, status)),
                open=status in {"open", "queued"},
                escalation_reason=reason,
                answered_at=answered,
                # У HITL черновик — памятка сотруднику, сравнивать с ответом нечего.
                draft_kept=text.strip() == draft.split(STAFF_NOTE)[0].strip()
                if text is not None and draft and route == "l2"
                else None,
            )
            for created, queue, status, reason, draft, text, answered in rows
        ]

    def reply(self, request_id: UUID, text: str) -> None:
        """Сохраняет один ответ и закрывает тикет. Повтор с тем же текстом безопасен."""
        key = str(request_id)
        with closing(connect_database(self.path)) as connection, connection:
            connection.execute("BEGIN IMMEDIATE")
            ticket = connection.execute(
                "SELECT status FROM tickets WHERE request_id = ?", (key,)
            ).fetchone()
            if ticket is None:
                raise TicketNotFound
            if ticket[0] != "open":
                saved = connection.execute(
                    "SELECT text FROM operator_replies WHERE request_id = ?", (key,)
                ).fetchone()
                if saved is None or saved[0] != text:
                    raise ReplyConflict
                return
            connection.execute(
                "INSERT INTO operator_replies (request_id, text, sent_at) VALUES (?, ?, ?)",
                (key, text, datetime.now(UTC).isoformat()),
            )
            connection.execute("UPDATE tickets SET status = 'closed' WHERE request_id = ?", (key,))
