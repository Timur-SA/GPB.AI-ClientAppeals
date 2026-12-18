import json
import re
import sqlite3
from contextlib import closing
from datetime import datetime
from pathlib import Path
from uuid import UUID, uuid4

from pipeline.DataModels import ACCEPTED_DECISIONS, HistoryMessage, ResolutionType
from pydantic import BaseModel, Field, field_validator

from .tools import REDACTION_PATTERN

CARD_TAG_PATTERN = re.compile(r"\[CARD_[0-9]+\]")


class L2Message(BaseModel):
    text_l2: str = Field(repr=False)
    mask_map: dict[str, str] = Field(repr=False)
    decision: str
    reasons: list[str]

    @field_validator("mask_map")
    @classmethod
    def keep_card_masks(cls, mask_map: dict[str, str]) -> dict[str, str]:
        return {
            tag: value
            for tag, value in mask_map.items()
            if CARD_TAG_PATTERN.fullmatch(tag)
            and (match := REDACTION_PATTERN.fullmatch(value)) is not None
            and match.lastgroup == "CARD"
        }


class ThreadNotFound(Exception):
    pass


class SQLiteHistory:
    def __init__(self, path: Path) -> None:
        self.path = path

    def initialize(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path)) as connection, connection:
            connection.executescript(
                """
                BEGIN IMMEDIATE;

                CREATE TABLE IF NOT EXISTS threads (
                    thread_id TEXT PRIMARY KEY,
                    client_id TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS messages (
                    sequence INTEGER PRIMARY KEY,
                    thread_id TEXT NOT NULL REFERENCES threads (thread_id),
                    request_id TEXT NOT NULL UNIQUE,
                    timestamp TEXT NOT NULL,
                    text_model TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS messages_thread_sequence
                    ON messages (thread_id, sequence);
                """
            )
            columns = {column[1] for column in connection.execute("PRAGMA table_info(messages)")}
            for column in ("text_l2", "l2_mask_map", "decision", "reasons"):
                if column not in columns:
                    # У ранее записанных сообщений нет решения входной проверки.
                    connection.execute(f"ALTER TABLE messages ADD COLUMN {column} TEXT")

    def append(
        self,
        client_id: str,
        thread_id: UUID | None,
        message: HistoryMessage,
        *,
        l2_message: L2Message | None = None,
    ) -> tuple[UUID, list[HistoryMessage]]:
        l2_columns = (
            (
                l2_message.text_l2,
                json.dumps(L2Message.keep_card_masks(l2_message.mask_map), ensure_ascii=False),
                l2_message.decision,
                json.dumps(l2_message.reasons, ensure_ascii=False),
            )
            if l2_message is not None
            else (None, None, None, None)
        )
        with closing(sqlite3.connect(self.path)) as connection, connection:
            connection.execute("PRAGMA foreign_keys = ON")
            connection.execute("BEGIN IMMEDIATE")
            if thread_id is None:
                thread_id = uuid4()
                connection.execute(
                    "INSERT INTO threads (thread_id, client_id) VALUES (?, ?)",
                    (str(thread_id), client_id),
                )
            elif (
                connection.execute(
                    "SELECT 1 FROM threads WHERE thread_id = ? AND client_id = ?",
                    (str(thread_id), client_id),
                ).fetchone()
                is None
            ):
                raise ThreadNotFound

            rows = connection.execute(
                f"""
                SELECT request_id, timestamp, text_model,
                    decision = ? AND sequence = (
                        SELECT MAX(sequence) FROM messages WHERE thread_id = ?
                    )
                FROM messages WHERE thread_id = ? AND decision IN ({", ".join("?" for _ in ACCEPTED_DECISIONS)})
                ORDER BY sequence
                """,
                (
                    ResolutionType.CLARIFY.value,
                    str(thread_id),
                    str(thread_id),
                    *sorted(ACCEPTED_DECISIONS),
                ),
            )
            history = [
                HistoryMessage(
                    request_id=request_id,
                    timestamp=datetime.fromisoformat(timestamp),
                    text_model=text,
                    awaiting_clarification=bool(awaiting_clarification),
                )
                for request_id, timestamp, text, awaiting_clarification in rows
            ]
            connection.execute(
                """
                INSERT INTO messages (
                    thread_id, request_id, timestamp, text_model,
                    text_l2, l2_mask_map, decision, reasons
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(thread_id),
                    message.request_id,
                    message.timestamp.isoformat(),
                    message.text_model,
                    *l2_columns,
                ),
            )

        return thread_id, history

    def update_l2(self, request_id: str, l2_message: L2Message) -> None:
        with closing(sqlite3.connect(self.path)) as connection, connection:
            connection.execute(
                """
                UPDATE messages
                SET text_l2 = ?, l2_mask_map = ?, decision = ?, reasons = ?
                WHERE request_id = ?
                """,
                (
                    l2_message.text_l2,
                    json.dumps(L2Message.keep_card_masks(l2_message.mask_map), ensure_ascii=False),
                    l2_message.decision,
                    json.dumps(l2_message.reasons, ensure_ascii=False),
                    request_id,
                ),
            )

    def get_l2_message(self, client_id: str, thread_id: UUID, request_id: str) -> L2Message | None:
        with closing(sqlite3.connect(self.path)) as connection:
            row = connection.execute(
                """
                SELECT m.text_l2, m.l2_mask_map, m.decision, m.reasons
                FROM messages AS m
                JOIN threads AS t ON t.thread_id = m.thread_id
                WHERE t.client_id = ? AND m.thread_id = ? AND m.request_id = ?
                    AND m.text_l2 IS NOT NULL AND m.l2_mask_map IS NOT NULL
                    AND m.decision IS NOT NULL AND m.reasons IS NOT NULL
                """,
                (client_id, str(thread_id), request_id),
            ).fetchone()
        if row is None:
            return None

        text_l2, mask_map, decision, reasons = row
        return L2Message(
            text_l2=text_l2,
            mask_map=json.loads(mask_map),
            decision=decision,
            reasons=json.loads(reasons),
        )
