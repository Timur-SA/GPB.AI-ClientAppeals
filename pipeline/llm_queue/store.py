"""Журнал заданий в базе API: из него задания попадают в Redis и сюда же приходят итоги."""

import logging
import time
from contextlib import closing
from hashlib import sha256
from pathlib import Path
from sqlite3 import Connection
from uuid import UUID

from pipeline.answers import build_faq_answer, faq_body, format_citation
from pipeline.DataModels import Classification
from pipeline.l2.briefing import STAFF_NOTE, DraftContext, check_generated_draft
from pipeline.orchestrator.costs import ExternalUsage, external_cost_details
from pipeline.output_guardrail import ReplyCitation, ReplyContext, check_reply
from pipeline.retrieval.chunks import Chunk
from pipeline.storage import connect_database
from pydantic import BaseModel, Field, JsonValue, TypeAdapter

from .messages import FAQ_GENERATE, L2_DRAFT, DraftJob, FaqJob, JobResult

logger = logging.getLogger(__name__)

# Если нейросеть не успела, клиент получает готовый ответ FAQ, а в L2 остаётся текст регламента.
DEADLINE_SECONDS = {FAQ_GENERATE: 90, L2_DRAFT: 900}
_USAGE = TypeAdapter(tuple[ExternalUsage, ...])


class _FaqSource(BaseModel):
    """Данные, по которым API сам проверяет готовый ответ. В Redis не передаются."""

    chunk: Chunk
    classification: Classification
    sensitive_values: tuple[str, ...] = Field(default=(), repr=False)


class _DraftSource(BaseModel):
    original_draft_digest: str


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
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS l2_external_usage (
                    request_id TEXT NOT NULL,
                    execution_id TEXT NOT NULL,
                    usage_json TEXT NOT NULL,
                    PRIMARY KEY (request_id, execution_id)
                )
                """
            )

    def add_faq(
        self,
        request_id: UUID,
        question: str,
        chunk: Chunk,
        classification: Classification,
        sensitive_values: tuple[str, ...] = (),
    ) -> None:
        """Ставит ответ в очередь. До итога тикет не виден как ждущий оператора."""
        answer = faq_body(chunk)
        if answer is None:
            raise ValueError("Источник не из FAQ")
        faq_question = chunk.text.split("\n\n", 2)[1].strip()
        job = FaqJob(
            request_id=request_id,
            question=question,
            faq_question=faq_question,
            faq_answer=answer,
            typical=_same(question, faq_question),
        )
        source = _FaqSource(
            chunk=chunk, classification=classification, sensitive_values=sensitive_values
        )
        with closing(connect_database(self.path)) as connection, connection:
            if self._add(connection, FAQ_GENERATE, job, source.model_dump_json()):
                connection.execute(
                    "UPDATE tickets SET status = 'queued' WHERE request_id = ?", (str(request_id),)
                )

    def add_draft(self, request_id: UUID, context: DraftContext) -> None:
        if context.reference is None or not context.regulation_excerpt:
            return
        key = str(request_id)
        with closing(connect_database(self.path)) as connection, connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                """
                SELECT draft FROM tickets
                WHERE request_id = ? AND status = 'open' AND queue != 'human_review'
                """,
                (key,),
            ).fetchone()
            if row is None:
                return
            source = _DraftSource(original_draft_digest=sha256(row[0].encode()).hexdigest())
            job = DraftJob(
                request_id=request_id,
                context=context,
                expires_at=time.time() + DEADLINE_SECONDS[L2_DRAFT],
            )
            self._add(connection, L2_DRAFT, job, source.model_dump_json())

    def draft_usage(self, request_id: UUID) -> dict[str, JsonValue] | None:
        key = str(request_id)
        with closing(connect_database(self.path)) as connection:
            row = connection.execute(
                "SELECT status FROM llm_jobs WHERE request_id = ? AND stream = ?",
                (key, L2_DRAFT),
            ).fetchone()
            if row is None:
                return None
            reports = connection.execute(
                "SELECT usage_json FROM l2_external_usage WHERE request_id = ?", (key,)
            ).fetchall()
        if reports:
            return external_cost_details(
                [call for (report,) in reports for call in _USAGE.validate_json(report)]
            )
        return {
            "cost_scope": "external_calls_only",
            "cost_status": "pending" if row[0] == "queued" else "unknown",
            "cost_rub": None,
            "external_call_count": None,
            "prompt_tokens": None,
            "completion_tokens": None,
        }

    @staticmethod
    def _add(connection: Connection, stream: str, job: FaqJob | DraftJob, source: str) -> bool:
        return (
            connection.execute(
                "INSERT OR IGNORE INTO llm_jobs (request_id, stream, payload, source, created_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (str(job.request_id), stream, job.model_dump_json(), source, time.time()),
            ).rowcount
            == 1
        )

    def status(self, request_id: UUID) -> str | None:
        with closing(connect_database(self.path)) as connection:
            row = connection.execute(
                "SELECT status FROM llm_jobs WHERE request_id = ?", (str(request_id),)
            ).fetchone()
        return row[0] if row else None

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
            rows.extend(
                connection.execute(
                    """
                    SELECT j.request_id
                    FROM llm_jobs AS j LEFT JOIN tickets AS t ON t.request_id = j.request_id
                    WHERE j.stream = ? AND j.status = 'queued'
                    AND (j.source = '' OR t.request_id IS NULL OR
                         t.status != 'open' OR t.queue = 'human_review')
                    """,
                    (L2_DRAFT,),
                )
            )
        for (request_id,) in dict.fromkeys(rows):
            logger.warning("LLM job expired: %s", request_id)
            self.finish(JobResult(request_id=UUID(request_id), outcome="failed"))

    def finish(self, result: JobResult) -> bool:
        """Применяет итог один раз. Повторный или опоздавший итог ничего не меняет."""
        key = str(result.request_id)
        with closing(connect_database(self.path)) as connection, connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                "SELECT stream, source, payload, status, created_at FROM llm_jobs "
                "WHERE request_id = ?",
                (key,),
            ).fetchone()
            if row is None:
                return False
            stream, source, payload, status, created_at = row
            if stream == L2_DRAFT and result.execution_id is not None:
                connection.execute(
                    """INSERT OR IGNORE INTO l2_external_usage
                       (request_id, execution_id, usage_json) VALUES (?, ?, ?)""",
                    (key, str(result.execution_id), _USAGE.dump_json(result.usage).decode()),
                )
            if status != "queued":
                return False
            outcome = result.outcome
            if stream == FAQ_GENERATE:
                self._finish_faq(connection, key, result, _FaqSource.model_validate_json(source))
            elif result.outcome == "ready":
                if not source or created_at + DEADLINE_SECONDS[L2_DRAFT] <= time.time():
                    outcome = "failed"
                elif not self._finish_draft(
                    connection,
                    key,
                    result.text,
                    _DraftSource.model_validate_json(source),
                    DraftJob.model_validate_json(payload),
                ):
                    outcome = "rejected"
            # Тексты больше не нужны: ответ и черновик уже лежат в своих таблицах.
            connection.execute(
                "UPDATE llm_jobs SET status = ?, payload = '', source = '' WHERE request_id = ?",
                (outcome, key),
            )
        return True

    @staticmethod
    def _finish_draft(
        connection: Connection, key: str, text: str, source: _DraftSource, job: DraftJob
    ) -> bool:
        row = connection.execute(
            "SELECT draft FROM tickets "
            "WHERE request_id = ? AND status = 'open' AND queue != 'human_review'",
            (key,),
        ).fetchone()
        text = text.strip()
        if (
            row is None
            or sha256(row[0].encode()).hexdigest() != source.original_draft_digest
            or not check_generated_draft(text, job.context)
        ):
            return False
        _, note, rest = row[0].partition(STAFF_NOTE)
        connection.execute(
            "UPDATE tickets SET draft = ? WHERE request_id = ?", (text + note + rest, key)
        )
        return True

    @staticmethod
    def _finish_faq(
        connection: Connection, key: str, result: JobResult, source: _FaqSource
    ) -> None:
        ticket = connection.execute(
            "SELECT client_id FROM tickets WHERE request_id = ? AND status = 'queued'", (key,)
        ).fetchone()
        if ticket is None:
            return  # Оператор забрал обращение, пока ответ готовился.
        if result.outcome == "rejected":
            connection.execute("UPDATE tickets SET status = 'open' WHERE request_id = ?", (key,))
            return
        chunk = source.chunk
        prepared = build_faq_answer(chunk)
        assert prepared is not None  # Проверено при постановке в очередь.
        text = prepared.text
        body = result.text.strip()
        if result.outcome == "ready" and body != prepared.body:
            # Нейросеть согласна, но последнее слово за правилами: числа, ПДн, обещания.
            verdict = check_reply(
                body,
                chunk,
                ReplyContext(
                    classification=source.classification,
                    auto_allowed=True,
                    grounding="supported",
                    selected_chunk_id=chunk.chunk_id,
                    sensitive_values=source.sensitive_values,
                ),
                ReplyCitation.from_chunk(chunk),
                model_toxicity=False,
            )
            if verdict.allowed:
                text = f"{body}\n\n{format_citation(chunk)}"
            else:
                logger.warning("Generated FAQ answer replaced by the original: %s", verdict.reason)
        connection.execute(
            "INSERT OR IGNORE INTO sent_replies (request_id, client_id, chunk_id, text, status) "
            "VALUES (?, ?, ?, ?, 'sent')",
            (key, ticket[0], chunk.chunk_id, text),
        )
        connection.execute(
            "UPDATE tickets SET status = 'auto-resolved' WHERE request_id = ?", (key,)
        )
