"""Idempotent local delivery of verified client replies."""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import closing
from pathlib import Path
from typing import Annotated, Literal
from uuid import UUID

from pipeline.agent_intake.tools import Tool
from pipeline.storage import connect_database
from pydantic import BaseModel, ConfigDict, StringConstraints

NonBlankString = Annotated[str, StringConstraints(strict=True, pattern=r"\S")]


class SendReplyArguments(BaseModel):
    model_config = ConfigDict(extra="forbid")

    request_id: UUID
    client_id: NonBlankString
    chunk_id: NonBlankString
    text: NonBlankString


class SendReplyResult(BaseModel):
    request_id: UUID
    status: Literal["sent"] = "sent"
    delivered: bool = True
    ticket_status: Literal["auto-resolved"] = "auto-resolved"


class ReplySender:
    def __init__(self, path: Path) -> None:
        self.path = path

    def initialize(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(connect_database(self.path)) as connection, connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS sent_replies (
                    request_id TEXT PRIMARY KEY,
                    client_id TEXT NOT NULL,
                    chunk_id TEXT NOT NULL,
                    text TEXT NOT NULL,
                    status TEXT NOT NULL
                )
                """
            )

    def send(self, arguments: SendReplyArguments) -> SendReplyResult:
        with closing(connect_database(self.path)) as connection, connection:
            connection.execute("BEGIN IMMEDIATE")
            key = str(arguments.request_id)
            payload = (arguments.client_id, arguments.chunk_id, arguments.text)
            ticket = connection.execute(
                "SELECT status FROM tickets WHERE request_id = ? AND client_id = ? "
                "AND queue != 'human_review' AND escalation_reason IS NULL AND handoff_source IS NULL",
                (key, arguments.client_id),
            ).fetchone()
            if ticket == ("auto-resolved",):
                # A crash after commit but before checkpointing can replay the node.
                saved = connection.execute(
                    "SELECT client_id, chunk_id, text FROM sent_replies "
                    "WHERE request_id = ? AND status = 'sent'",
                    (key,),
                ).fetchone()
                if saved != payload:
                    raise RuntimeError("conflicting reply")
            elif ticket == ("open",):
                connection.execute(
                    "INSERT INTO sent_replies (request_id, client_id, chunk_id, text, status) "
                    "VALUES (?, ?, ?, ?, 'sent')",
                    (key, *payload),
                )
                connection.execute(
                    "UPDATE tickets SET status = 'auto-resolved' WHERE request_id = ?", (key,)
                )
            else:
                raise RuntimeError("ticket no longer eligible for automatic delivery")
        return SendReplyResult(request_id=arguments.request_id)

    def get_status(self, request_id: UUID) -> str | None:
        with closing(connect_database(self.path)) as connection:
            row = connection.execute(
                "SELECT status FROM sent_replies WHERE request_id = ?", (str(request_id),)
            ).fetchone()
        return str(row[0]) if row is not None else None


def send_reply_tool(sender: ReplySender) -> Tool[SendReplyArguments, SendReplyResult]:
    def handler(arguments: SendReplyArguments) -> Mapping[str, object]:
        return sender.send(arguments).model_dump(mode="python")

    return Tool(SendReplyArguments, SendReplyResult, handler)
