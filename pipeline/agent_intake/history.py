import sqlite3
from contextlib import closing
from datetime import datetime
from pathlib import Path
from uuid import UUID, uuid4

from pipeline.DataModels import HistoryMessage


class ThreadNotFound(Exception):
    pass


class SQLiteHistory:
    def __init__(self, path: Path) -> None:
        self.path = path

    def initialize(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path)) as connection:
            connection.executescript(
                """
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

    def append(
        self, client_id: str, thread_id: UUID | None, message: HistoryMessage
    ) -> tuple[UUID, list[HistoryMessage]]:
        with closing(sqlite3.connect(self.path)) as connection, connection:
            connection.execute("PRAGMA foreign_keys = ON")
            connection.execute("BEGIN IMMEDIATE")
            if thread_id is None:
                thread_id = uuid4()
                connection.execute(
                    "INSERT INTO threads (thread_id, client_id) VALUES (?, ?)",
                    (str(thread_id), client_id),
                )
            elif connection.execute(
                "SELECT 1 FROM threads WHERE thread_id = ? AND client_id = ?",
                (str(thread_id), client_id),
            ).fetchone() is None:
                raise ThreadNotFound

            rows = connection.execute(
                """
                SELECT request_id, timestamp, text_model
                FROM messages WHERE thread_id = ? ORDER BY sequence
                """,
                (str(thread_id),),
            )
            history = [
                HistoryMessage(
                    request_id=request_id,
                    timestamp=datetime.fromisoformat(timestamp),
                    text_model=text,
                )
                for request_id, timestamp, text in rows
            ]
            connection.execute(
                """
                INSERT INTO messages (thread_id, request_id, timestamp, text_model)
                VALUES (?, ?, ?, ?)
                """,
                (
                    str(thread_id),
                    message.request_id,
                    message.timestamp.isoformat(),
                    message.text_model,
                ),
            )

        return thread_id, history
