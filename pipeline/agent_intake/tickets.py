"""Idempotent local ticket tools and persistence for the MVP."""

from __future__ import annotations

import json
from collections.abc import Mapping
from contextlib import closing
from pathlib import Path
from sqlite3 import Connection
from typing import Annotated
from uuid import UUID, uuid4

from pipeline.DataModels import EscalationReason, Priority
from pipeline.storage import connect_database
from pydantic import BaseModel, ConfigDict, Field, JsonValue, StringConstraints

from .sessions import RequestConflict
from .tools import Tool

NonBlankString = Annotated[str, StringConstraints(strict=True, pattern=r"\S")]


class TicketCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    request_id: UUID
    client_id: NonBlankString
    product: NonBlankString
    priority: Priority = Priority.NORMAL
    entities: dict[str, JsonValue] = Field(default_factory=dict)
    summary: str = ""
    draft: str = ""


class RouteTicketRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    product: NonBlankString


class EscalateTicketRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    reason: NonBlankString
    priority: Priority
    entities: dict[str, JsonValue] = Field(default_factory=dict)
    summary: str
    draft: str


class TicketRecord(BaseModel):
    ticket_id: UUID
    request_id: UUID
    client_id: str
    product: str
    queue: str
    priority: Priority
    entities: dict[str, JsonValue]
    summary: str
    draft: str
    escalation_reason: str | None = None
    status: str = "open"


class ResolveTicketArguments(BaseModel):
    model_config = ConfigDict(extra="forbid")

    request_id: UUID


class CreateTicketResult(TicketRecord):
    created: bool


class CreateTicketArguments(TicketCreate):
    pass


class RouteTicketArguments(BaseModel):
    model_config = ConfigDict(extra="forbid")

    request_id: UUID
    product: NonBlankString


class EscalateTicketArguments(EscalateTicketRequest):
    request_id: UUID


class TicketNotFound(Exception):
    pass


def product_queue(product: str) -> str:
    normalized = product.casefold().replace("ё", "е").strip()
    routes = {
        "card": "cards",
        "cards": "cards",
        "карта": "cards",
        "карты": "cards",
        "deposit": "deposits",
        "deposits": "deposits",
        "вклад": "deposits",
        "вклады": "deposits",
        "account": "accounts",
        "accounts": "accounts",
        "счет": "accounts",
        "счета": "accounts",
        "loan": "loans",
        "loans": "loans",
        "кредит": "loans",
        "кредиты": "loans",
        "payment": "payments",
        "payments": "payments",
        "платеж": "payments",
        "платежи": "payments",
        "business_account": "business",
        "business_card": "business",
        "business": "business",
        "dbo_tech": "dbo_tech",
        "premium_service": "premium",
        "premium": "premium",
        "private_service": "private",
        "investments": "private",
        "mortgage": "loans",
    }
    return routes.get(normalized, "general")


class TicketRepository:
    def __init__(self, path: Path) -> None:
        self.path = path

    def initialize(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(connect_database(self.path)) as connection, connection:
            connection.execute("BEGIN IMMEDIATE")
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS tickets (
                    ticket_id TEXT PRIMARY KEY,
                    request_id TEXT NOT NULL UNIQUE,
                    client_id TEXT NOT NULL,
                    product TEXT NOT NULL,
                    queue TEXT NOT NULL,
                    priority TEXT NOT NULL,
                    entities_json TEXT NOT NULL,
                    summary TEXT NOT NULL,
                    draft TEXT NOT NULL,
                    escalation_reason TEXT,
                    status TEXT NOT NULL DEFAULT 'open',
                    handoff_source TEXT
                )
                """
            )
            columns = {
                row[1] for row in connection.execute("PRAGMA table_info(tickets)").fetchall()
            }
            if "status" not in columns:
                connection.execute(
                    "ALTER TABLE tickets ADD COLUMN status TEXT NOT NULL DEFAULT 'open'"
                )
            if "handoff_source" not in columns:
                connection.execute("ALTER TABLE tickets ADD COLUMN handoff_source TEXT")
            # operator_request was the dedicated desk action before ownership
            # was persisted. Free-form and shared policy codes stay unknown.
            connection.execute(
                "UPDATE tickets SET handoff_source = 'manual_escalation' "
                "WHERE handoff_source IS NULL AND queue = 'human_review' "
                "AND escalation_reason = 'operator_request'"
            )

    def create(self, arguments: TicketCreate) -> tuple[TicketRecord, bool]:
        with closing(connect_database(self.path)) as connection, connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                "SELECT * FROM tickets WHERE request_id = ?", (str(arguments.request_id),)
            ).fetchone()
            created = row is None
            if created:
                record = TicketRecord(
                    ticket_id=uuid4(),
                    request_id=arguments.request_id,
                    client_id=arguments.client_id,
                    product=arguments.product,
                    queue=product_queue(arguments.product),
                    priority=arguments.priority,
                    entities=arguments.entities,
                    summary=arguments.summary,
                    draft=arguments.draft,
                )
                connection.execute(
                    """
                    INSERT INTO tickets (
                        ticket_id, request_id, client_id, product, queue, priority,
                        entities_json, summary, draft, escalation_reason, status
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?)
                    """,
                    (
                        str(record.ticket_id),
                        str(record.request_id),
                        record.client_id,
                        record.product,
                        record.queue,
                        record.priority.value,
                        json.dumps(record.entities, ensure_ascii=False, sort_keys=True),
                        record.summary,
                        record.draft,
                        record.status,
                    ),
                )
                return record, True
            existing = self._to_record(row)
            if existing.client_id != arguments.client_id:
                raise RequestConflict
            return existing, False

    @staticmethod
    def _cancel_pending_answer(connection: Connection, request_id: UUID) -> None:
        # Only JobStore can claim a ticket as queued. Serialize revocation with
        # finish() so a worker cannot commit between a handoff and cancellation.
        key = (str(request_id),)
        if connection.execute(
            "UPDATE tickets SET status = 'open' WHERE request_id = ? AND status = 'queued'",
            key,
        ).rowcount:
            connection.execute(
                "UPDATE llm_jobs SET status = 'cancelled', payload = '', source = '' "
                "WHERE request_id = ? AND status = 'queued'",
                key,
            )

    def route(self, request_id: UUID, product: str, *, automatic: bool = False) -> TicketRecord:
        with closing(connect_database(self.path)) as connection, connection:
            connection.execute("BEGIN IMMEDIATE")
            if automatic:
                owned = connection.execute(
                    "SELECT * FROM tickets WHERE request_id = ? AND handoff_source IN "
                    "('manual_route', 'manual_escalation')",
                    (str(request_id),),
                ).fetchone()
                if owned is not None:
                    return self._to_record(owned)
            self._cancel_pending_answer(connection, request_id)
            cursor = connection.execute(
                """
                UPDATE tickets
                SET product = ?,
                    handoff_source = CASE
                        WHEN queue = 'human_review' OR escalation_reason IS NOT NULL OR status != 'open'
                        THEN handoff_source
                        ELSE ?
                    END,
                    queue = CASE
                        WHEN queue = 'human_review' OR escalation_reason IS NOT NULL
                        THEN 'human_review'
                        ELSE ?
                    END
                WHERE request_id = ?
                """,
                (
                    product,
                    "automatic_route" if automatic else "manual_route",
                    product_queue(product),
                    str(request_id),
                ),
            )
            if cursor.rowcount == 0:
                raise TicketNotFound
            row = connection.execute(
                "SELECT * FROM tickets WHERE request_id = ?", (str(request_id),)
            ).fetchone()
            return self._to_record(row)

    def escalate(
        self, request_id: UUID, request: EscalateTicketRequest, *, automatic: bool = False
    ) -> TicketRecord:
        with closing(connect_database(self.path)) as connection, connection:
            connection.execute("BEGIN IMMEDIATE")
            if automatic:
                # A manual queue change supersedes technical rollback only.
                # Mandatory safety escalations still take precedence over it.
                row = connection.execute(
                    "SELECT * FROM tickets WHERE request_id = ? AND "
                    "(status NOT IN ('open', 'queued') OR escalation_reason IS NOT NULL "
                    "OR (handoff_source = 'manual_route' AND ?))",
                    (str(request_id), request.reason == EscalationReason.SYSTEM_FALLBACK),
                ).fetchone()
                if row is not None:
                    return self._to_record(row)
            self._cancel_pending_answer(connection, request_id)
            cursor = connection.execute(
                """
                UPDATE tickets SET queue = 'human_review', escalation_reason = ?, priority = ?,
                    entities_json = ?, summary = ?, draft = ?, handoff_source = ?,
                    status = CASE WHEN status IN ('auto-resolved', 'queued') THEN 'open' ELSE status END
                WHERE request_id = ?
                """,
                (
                    request.reason,
                    request.priority.value,
                    json.dumps(request.entities, ensure_ascii=False, sort_keys=True),
                    request.summary,
                    request.draft,
                    "automatic_escalation" if automatic else "manual_escalation",
                    str(request_id),
                ),
            )
            if cursor.rowcount == 0:
                raise TicketNotFound
            row = connection.execute(
                "SELECT * FROM tickets WHERE request_id = ?", (str(request_id),)
            ).fetchone()
            return self._to_record(row)

    def resolve(self, request_id: UUID, status: str = "auto-resolved") -> TicketRecord:
        with closing(connect_database(self.path)) as connection, connection:
            connection.execute("BEGIN IMMEDIATE")
            cursor = connection.execute(
                "UPDATE tickets SET status = ? WHERE request_id = ?",
                (status, str(request_id)),
            )
            if cursor.rowcount == 0:
                raise TicketNotFound
            row = connection.execute(
                "SELECT * FROM tickets WHERE request_id = ?", (str(request_id),)
            ).fetchone()
            return self._to_record(row)

    def get(self, request_id: UUID) -> TicketRecord:
        with closing(connect_database(self.path)) as connection:
            row = connection.execute(
                "SELECT * FROM tickets WHERE request_id = ?", (str(request_id),)
            ).fetchone()
        if row is None:
            raise TicketNotFound
        return self._to_record(row)

    @staticmethod
    def _to_record(row: tuple[object, ...]) -> TicketRecord:
        (
            ticket_id,
            request_id,
            client_id,
            product,
            queue,
            priority,
            entities_json,
            summary,
            draft,
            escalation_reason,
        ) = row[:10]
        status = str(row[10]) if len(row) > 10 else "open"
        return TicketRecord(
            ticket_id=UUID(str(ticket_id)),
            request_id=UUID(str(request_id)),
            client_id=str(client_id),
            product=str(product),
            queue=str(queue),
            priority=Priority(str(priority)),
            entities=json.loads(str(entities_json)),
            summary=str(summary),
            draft=str(draft),
            escalation_reason=str(escalation_reason) if escalation_reason is not None else None,
            status=status,
        )


class TicketTools:
    def __init__(self, repository: TicketRepository, *, automatic: bool = False) -> None:
        self.automatic = automatic
        self.repository = repository
        self.create_ticket = Tool[CreateTicketArguments, CreateTicketResult](
            CreateTicketArguments,
            CreateTicketResult,
            self._create,
        )
        self.route_ticket = Tool[RouteTicketArguments, TicketRecord](
            RouteTicketArguments,
            TicketRecord,
            self._route,
        )
        self.escalate_to_human = Tool[EscalateTicketArguments, TicketRecord](
            EscalateTicketArguments,
            TicketRecord,
            self._escalate,
        )
        self.resolve_ticket = Tool[ResolveTicketArguments, TicketRecord](
            ResolveTicketArguments,
            TicketRecord,
            self._resolve,
        )

    def _create(self, arguments: CreateTicketArguments) -> Mapping[str, object]:
        record, created = self.repository.create(arguments)
        return {**record.model_dump(mode="python"), "created": created}

    def _route(self, arguments: RouteTicketArguments) -> Mapping[str, object]:
        record = self.repository.route(
            arguments.request_id, arguments.product, automatic=self.automatic
        )
        return record.model_dump(mode="python")

    def _escalate(self, arguments: EscalateTicketArguments) -> Mapping[str, object]:
        request = EscalateTicketRequest(
            reason=arguments.reason,
            priority=arguments.priority,
            entities=arguments.entities,
            summary=arguments.summary,
            draft=arguments.draft,
        )
        record = self.repository.escalate(arguments.request_id, request, automatic=self.automatic)
        return record.model_dump(mode="python")

    def _resolve(self, arguments: ResolveTicketArguments) -> Mapping[str, object]:
        record = self.repository.resolve(arguments.request_id)
        return record.model_dump(mode="python")
