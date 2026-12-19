import json
import re
from contextlib import closing
from datetime import datetime
from pathlib import Path
from uuid import UUID, uuid4

from pipeline.DataModels import ACCEPTED_DECISIONS, HistoryMessage, ResolutionType
from pipeline.storage import connect_database, enable_wal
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
        enable_wal(self.path)
        with closing(connect_database(self.path)) as connection, connection:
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

                CREATE TABLE IF NOT EXISTS message_feedback (
                    request_id TEXT PRIMARY KEY REFERENCES messages (request_id),
                    rating INTEGER NOT NULL CHECK (rating BETWEEN 1 AND 5)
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
        with closing(connect_database(self.path)) as connection, connection:
            connection.execute("PRAGMA foreign_keys = ON")
            connection.execute("BEGIN IMMEDIATE")
            existing = connection.execute(
                "SELECT thread_id FROM messages WHERE request_id = ?", (message.request_id,)
            ).fetchone()
            if existing is not None:
                saved_thread = UUID(existing[0])
                if thread_id is not None and thread_id != saved_thread:
                    raise ThreadNotFound
                thread_id = saved_thread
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
                        SELECT MAX(sequence) FROM messages
                        WHERE thread_id = ? AND sequence < COALESCE(
                            (SELECT sequence FROM messages WHERE request_id = ?), 9223372036854775807
                        )
                    )
                FROM messages WHERE thread_id = ? AND sequence < COALESCE(
                    (SELECT sequence FROM messages WHERE request_id = ?), 9223372036854775807
                ) AND decision IN ({", ".join("?" for _ in ACCEPTED_DECISIONS)})
                ORDER BY sequence
                """,
                (
                    ResolutionType.CLARIFY.value,
                    str(thread_id),
                    message.request_id,
                    str(thread_id),
                    message.request_id,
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
                INSERT OR IGNORE INTO messages (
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

    def restore(
        self, client_id: str, thread_id: UUID, request_id: str
    ) -> tuple[str, list[HistoryMessage], L2Message]:
        stored = self.get_l2_message(client_id, thread_id, request_id)
        if stored is None:
            raise ThreadNotFound
        with closing(connect_database(self.path)) as connection:
            rows = connection.execute(
                f"""
                SELECT request_id, timestamp, text_model,
                    decision = ? AND sequence = (
                        SELECT MAX(sequence) FROM messages
                        WHERE thread_id = ? AND sequence < (
                            SELECT sequence FROM messages WHERE request_id = ?
                        )
                    )
                FROM messages WHERE thread_id = ? AND (
                    request_id = ? OR (
                        sequence < (SELECT sequence FROM messages WHERE request_id = ?)
                        AND decision IN ({", ".join("?" for _ in ACCEPTED_DECISIONS)})
                    )
                ) ORDER BY sequence
                """,
                (
                    ResolutionType.CLARIFY.value,
                    str(thread_id),
                    request_id,
                    str(thread_id),
                    request_id,
                    request_id,
                    *sorted(ACCEPTED_DECISIONS),
                ),
            ).fetchall()
        history = [
            HistoryMessage(
                request_id=key,
                timestamp=datetime.fromisoformat(timestamp),
                text_model=text,
                awaiting_clarification=bool(awaiting_clarification),
            )
            for key, timestamp, text, awaiting_clarification in rows
        ]
        return history[-1].text_model, history[:-1], stored

    def feedback(self, request_id: UUID, client_id: str, rating: int) -> UUID:
        with closing(connect_database(self.path)) as connection, connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                """
                SELECT m.thread_id FROM messages AS m
                JOIN threads AS t ON t.thread_id = m.thread_id
                WHERE m.request_id = ? AND t.client_id = ?
                  AND m.decision IN ('auto', 'l2', 'escalated', 'clarify')
                """,
                (str(request_id), client_id),
            ).fetchone()
            if row is None:
                raise ThreadNotFound
            connection.execute(
                """
                INSERT INTO message_feedback (request_id, rating) VALUES (?, ?)
                ON CONFLICT (request_id) DO UPDATE SET rating = excluded.rating
                """,
                (str(request_id), rating),
            )
        return UUID(row[0])

    def update_l2(self, request_id: str, l2_message: L2Message) -> None:
        with closing(connect_database(self.path)) as connection, connection:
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
        with closing(connect_database(self.path)) as connection:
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
