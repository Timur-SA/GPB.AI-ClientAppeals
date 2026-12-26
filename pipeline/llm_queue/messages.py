"""Очереди Redis и задания, которые по ним передаются."""

from typing import Literal
from uuid import UUID

from pipeline.l2.briefing import DraftContext
from pipeline.orchestrator.costs import ExternalUsage
from pydantic import BaseModel, Field

FAQ_GENERATE = "q:faq_gen"
FAQ_VERIFY = "q:faq_verify"
L2_DRAFT = "q:l2_draft"
RESULTS = "q:results"

type Outcome = Literal["ready", "rejected", "failed"]


class FaqJob(BaseModel):
    """Вопрос клиента и найденный фрагмент FAQ. Проходит генерацию и проверку."""

    request_id: UUID
    question: str = Field(repr=False)
    faq_question: str
    faq_answer: str = Field(repr=False)
    # Клиент задал вопрос из FAQ дословно, первый раз отвечаем готовым текстом.
    typical: bool = False
    attempt: int = 1
    answer: str = Field(default="", repr=False)
    remark: str = Field(default="", repr=False)


class DraftJob(BaseModel):
    request_id: UUID
    context: DraftContext = Field(repr=False)
    expires_at: float | None = None


class JobResult(BaseModel):
    request_id: UUID
    outcome: Outcome
    text: str = Field(default="", repr=False)
    execution_id: UUID | None = None
    usage: tuple[ExternalUsage, ...] = Field(default=(), max_length=3)
