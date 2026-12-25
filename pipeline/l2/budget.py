"""Shared, conservative prepaid ledger. Amounts are integer millionths of a USD."""

import os
import sqlite3
from contextlib import closing

HARD_LIMIT = 8_000_000


class NoBudget(RuntimeError):
    pass


def _check(*, reserve: bool) -> bool:
    path = os.getenv("OPENROUTER_BUDGET_DB", "").strip()
    try:
        limit = int(os.getenv("OPENROUTER_BUDGET_MICROUSD", "0"))
        # A trusted ceiling for the most expensive permitted request, including
        # prompt, generated/reasoning tokens and any provider fees. Never refund
        # a failed call: acceptance by the provider may already be irreversible.
        ceiling = int(os.getenv("OPENROUTER_MAX_CALL_MICROUSD", "0"))
        if not path or path == ":memory:" or not 0 < ceiling <= limit <= HARD_LIMIT:
            return False
        with closing(sqlite3.connect(path, timeout=1)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("CREATE TABLE IF NOT EXISTS reservations (amount INTEGER NOT NULL)")
            total = db.execute("SELECT COALESCE(SUM(amount),0) FROM reservations").fetchone()[0]
            if total < 0 or total + ceiling > limit:
                return False
            if reserve:
                db.execute("INSERT INTO reservations VALUES (?)", (ceiling,))
            return True
    except ValueError, sqlite3.Error:
        return False


def has_budget() -> bool:
    return _check(reserve=False)


def reserve_call() -> None:
    if not _check(reserve=True):
        raise NoBudget("No shared OpenRouter request budget available")
