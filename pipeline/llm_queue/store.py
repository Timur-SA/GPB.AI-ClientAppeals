"""Журнал заданий в базе API: из него задания попадают в Redis и сюда же приходят итоги."""

import logging
import time
from contextlib import closing
from pathlib import Path
from sqlite3 import Connection
from uuid import UUID

from pipeline.agent_intake.cabinet import STAFF_NOTE
from pipeline.answers import build_faq_answer, check_verified_answer, faq_body
from pipeline.DataModels import Classification
from pipeline.l2.briefing import DraftContext
from pipeline.retrieval.chunks import Chunk
from pipeline.retrieval.verified_faq import live_candidate
from pipeline.storage import connect_database
from pydantic import BaseModel, Field

from .messages import FAQ_GENERATE, L2_DRAFT, DraftJob, FaqJob, JobResult, SourceChunk

logger = logging.getLogger(__name__)

# Если нейросеть не успела, обращение уходит специалисту L2 (fail-closed).
DEADLINE_SECONDS = {FAQ_GENERATE: 45, L2_DRAFT: 900}


class _AnswerSource(BaseModel):
    """Данные, по которым API сам проверяет готовый ответ. В Redis не передаются."""

    question: str = Field(default="", repr=False)
    chunks: list[Chunk]
    classification: Classification
    sensitive_values: tuple[str, ...] = Field(default=(), repr=False)


def _same(left: str, right: str) -> bool:
    def words(text: str) -> str:
        return " ".join(text.casefold().replace("ё", "е").split()).rstrip("?.! ")

    return words(left) == words(right)


class JobStore:
    def __init__(self, path: Path) -> None:
        self.path = path

    def initialize(self) -> None:
        with closing(connect_database(self.path)) as connection, connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS llm_jobs (
                    request_id TEXT PRIMARY KEY,
                    stream TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'queued',
                    published INTEGER NOT NULL DEFAULT 0,
                    payload TEXT NOT NULL,
                    source TEXT NOT NULL,
                    created_at REAL NOT NULL
                )
                """
            )

    def add_answer(
        self,
        request_id: UUID,
        question: str,
        chunks: list[Chunk],
        classification: Classification,
        sensitive_values: tuple[str, ...] = (),
        *,
        started_at: float | None = None,
    ) -> None:
        """Ставит ответ в очередь. До итога тикет не виден как ждущий оператора."""
        if len(chunks) != 1 or not live_candidate(question, classification, chunks[0]):
            raise ValueError("Expected a single applicable source")
        started_at = started_at if started_at is not None else time.time()
        faq_chunk = next((chunk for chunk in chunks if faq_body(chunk) is not None), None)
        faq_answer = faq_body(faq_chunk) if faq_chunk is not None else ""
        faq_question = faq_chunk.text.split("\n\n", 2)[1].strip() if faq_chunk is not None else ""
        job = FaqJob(
            request_id=request_id,
            expires_at=started_at + DEADLINE_SECONDS[FAQ_GENERATE],
            question=question,
            sources=[
                SourceChunk(chunk_id=chunk.chunk_id, section=chunk.section, text=chunk.text)
                for chunk in chunks
            ],
            faq_question=faq_question,
            faq_answer=faq_answer or "",
            typical=bool(faq_chunk and _same(question, faq_question)),
            mode="faq" if faq_answer else "llm",
        )
        source = _AnswerSource(
            chunks=chunks,
            classification=classification,
            sensitive_values=sensitive_values,
            question=question,
        )
        with closing(connect_database(self.path)) as connection, connection:
            connection.execute("BEGIN IMMEDIATE")
            key = str(request_id)
            if self._add(connection, FAQ_GENERATE, job, source.model_dump_json()):
                claimed = connection.execute(
                    "UPDATE tickets SET status = 'queued' WHERE request_id = ? AND status = 'open' "
                    "AND queue != 'human_review' AND escalation_reason IS NULL AND handoff_source IS NULL",
                    (key,),
                )
                if not claimed.rowcount:
                    # Roll back the outbox insert along with the failed claim.
                    raise RuntimeError("ticket no longer eligible for queueing")
            elif not connection.execute(
                # Replaying an acknowledged outbox insert after a checkpoint
                # crash reproduces the original POST receipt. The worker may
                # already have finished. Never reopen, resend or republish.
                "SELECT 1 FROM llm_jobs WHERE request_id = ? AND stream = ? "
                "AND status IN ('queued', 'ready', 'rejected', 'failed', 'cancelled')",
                (key, FAQ_GENERATE),
            ).fetchone():
                raise RuntimeError("conflicting outbox job")

    def add_faq(
        self,
        request_id: UUID,
        question: str,
        chunk: Chunk,
        classification: Classification,
        sensitive_values: tuple[str, ...] = (),
    ) -> None:
        self.add_answer(request_id, question, [chunk], classification, sensitive_values)

    def add_draft(self, request_id: UUID, context: DraftContext) -> None:
        with closing(connect_database(self.path)) as connection, connection:
            self._add(connection, L2_DRAFT, DraftJob(request_id=request_id, context=context), "")

    @staticmethod
    def _add(connection: Connection, stream: str, job: FaqJob | DraftJob, source: str) -> bool:
        return (
            connection.execute(
                "INSERT OR IGNORE INTO llm_jobs (request_id, stream, payload, source, created_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (
                    str(job.request_id),
                    stream,
                    job.model_dump_json(),
                    source,
                    job.expires_at - DEADLINE_SECONDS[FAQ_GENERATE]
                    if isinstance(job, FaqJob)
                    else time.time(),
                ),
            ).rowcount
            == 1
        )

    def status(self, request_id: UUID) -> str | None:
        with closing(connect_database(self.path)) as connection:
            row = connection.execute(
                "SELECT status FROM llm_jobs WHERE request_id = ?", (str(request_id),)
            ).fetchone()
        return row[0] if row else None

    def receipt_status(self, request_id: UUID) -> str | None:
        # Preserve the existing POST vocabulary used by clients to hide
        # undelivered drafts. /outcome exposes the precise cancellation state.
        status = self.status(request_id)
        return "rejected" if status == "cancelled" else status

    def unpublished(self) -> list[tuple[str, str, str]]:
        with closing(connect_database(self.path)) as connection:
            return connection.execute(
                "SELECT request_id, stream, payload FROM llm_jobs "
                "WHERE status = 'queued' AND published = 0 ORDER BY created_at LIMIT 100"
            ).fetchall()

    def mark_published(self, request_id: str) -> None:
        with closing(connect_database(self.path)) as connection, connection:
            connection.execute(
                "UPDATE llm_jobs SET published = 1 WHERE request_id = ?", (request_id,)
            )

    def expire(self) -> None:
        """Завершает задания, по которым нейросеть не ответила вовремя."""
        now = time.time()
        with closing(connect_database(self.path)) as connection:
            rows = [
                row
                for stream, seconds in DEADLINE_SECONDS.items()
                for row in connection.execute(
                    "SELECT request_id FROM llm_jobs "
                    "WHERE status = 'queued' AND stream = ? AND created_at < ?",
                    (stream, now - seconds),
                )
            ]
        for (request_id,) in rows:
            logger.warning("LLM job expired: %s", request_id)
            self.finish(JobResult(request_id=UUID(request_id), outcome="failed"))

    def finish(self, result: JobResult) -> bool:
        """Применяет итог один раз. Повторный или опоздавший итог ничего не меняет."""
        key = str(result.request_id)
        with closing(connect_database(self.path)) as connection, connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                "SELECT stream, source, created_at FROM llm_jobs WHERE request_id = ? AND status = 'queued'",
                (key,),
            ).fetchone()
            if row is None:
                return False
            stream, source, created_at = row
            if time.time() >= created_at + DEADLINE_SECONDS[stream]:
                result = JobResult(request_id=result.request_id, outcome="failed")
            if stream == FAQ_GENERATE:
                sent = self._finish_answer(
                    connection,
                    key,
                    result,
                    _AnswerSource.model_validate_json(source),
                    created_at + DEADLINE_SECONDS[stream],
                )
                if not sent and result.outcome == "ready":
                    result = JobResult(request_id=result.request_id, outcome="rejected")
            elif result.outcome == "ready":
                self._finish_draft(connection, key, result.text)
            # Тексты больше не нужны: ответ и черновик уже лежат в своих таблицах.
            connection.execute(
                "UPDATE llm_jobs SET status = ?, payload = '', source = '' WHERE request_id = ?",
                (result.outcome, key),
            )
        return True

    @staticmethod
    def _finish_draft(connection: Connection, key: str, text: str) -> None:
        row = connection.execute(
            "SELECT draft FROM tickets "
            "WHERE request_id = ? AND status = 'open' AND queue != 'human_review'",
            (key,),
        ).fetchone()
        text = text.split(STAFF_NOTE)[0].strip()
        if row is None or not text:
            return  # Оператор уже ответил или передал обращение дальше.
        _, note, rest = row[0].partition(STAFF_NOTE)
        connection.execute(
            "UPDATE tickets SET draft = ? WHERE request_id = ?", (text + note + rest, key)
        )

    @staticmethod
    def _finish_answer(
        connection: Connection,
        key: str,
        result: JobResult,
        source: _AnswerSource,
        deadline: float,
    ) -> bool:
        ticket = connection.execute(
            "SELECT client_id FROM tickets WHERE request_id = ? AND status = 'queued' "
            "AND queue != 'human_review' AND escalation_reason IS NULL",
            (key,),
        ).fetchone()
        if ticket is None:
            return False
        chunk = source.chunks[0] if len(source.chunks) == 1 else None
        answer = build_faq_answer(chunk) if chunk else None
        # The model may select evidence, but cannot change facts or splice claims.
        # Verify the entire final body against the immutable, scored source again.
        if (
            result.outcome == "ready"
            and result.verified
            and chunk
            and answer
            and (card := live_candidate(source.question, source.classification, chunk))
            # Only the exact verified quote can be rendered with the approved
            # table separator. Never normalize or splice model-supplied facts.
            and result.text.strip() == card.evidence
            and answer.body == card.answer
            and check_verified_answer(
                answer, chunk, source.classification, sensitive_values=source.sensitive_values
            ).allowed
            and time.time() < deadline
        ):
            inserted = connection.execute(
                "INSERT OR IGNORE INTO sent_replies (request_id, client_id, chunk_id, text, status) "
                "VALUES (?, ?, ?, ?, 'sent')",
                (key, ticket[0], chunk.chunk_id, answer.text),
            )
            if inserted.rowcount == 1:
                connection.execute(
                    "UPDATE tickets SET status = 'auto-resolved' WHERE request_id = ?", (key,)
                )
                return True
        connection.execute("UPDATE tickets SET status = 'open' WHERE request_id = ?", (key,))
        return False
