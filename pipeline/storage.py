import sqlite3
from contextlib import closing
from pathlib import Path
from time import monotonic, sleep

DATABASE_TIMEOUT = 30


def connect_database(path: Path) -> sqlite3.Connection:
    return sqlite3.connect(path, timeout=DATABASE_TIMEOUT)


def enable_wal(path: Path) -> None:
    deadline = monotonic() + DATABASE_TIMEOUT
    while True:
        try:
            with closing(connect_database(path)) as connection:
                connection.execute("PRAGMA journal_mode = WAL").fetchone()
        except sqlite3.OperationalError as error:
            # SQLite can skip its busy handler when workers switch modes at the same time.
            code = error.sqlite_errorcode & 0xFF
            if code not in {sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED} or monotonic() >= deadline:
                raise
            sleep(0.05)
        else:
            return
