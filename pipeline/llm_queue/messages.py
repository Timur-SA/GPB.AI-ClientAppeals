"""Очереди Redis и задания, которые по ним передаются."""

from typing import Literal
from uuid import UUID

from pipeline.l2.briefing import DraftContext
from pydantic import BaseModel, Field

FAQ_GENERATE = "q:faq_gen"
FAQ_VERIFY = "q:faq_verify"
L2_DRAFT = "q:l2_draft"
RESULTS = "q:results"

type Outcome = Literal["ready", "rejected", "failed"]


class SourceChunk(BaseModel):
    """Фрагмент источника, нужный генератору и верификатору."""

    chunk_id: str
    section: str
    text: str = Field(repr=False)


class FaqJob(BaseModel):
    """Вопрос клиента и источники. Проходит генерацию и проверку."""

    request_id: UUID
    expires_at: float = Field(default=0, allow_inf_nan=False)
    question: str = Field(repr=False)
    sources: list[SourceChunk] = Field(default_factory=list, repr=False)
    faq_question: str = ""
    faq_answer: str = Field(default="", repr=False)
    # Клиент задал вопрос из FAQ дословно, это влияет только на стартовый черновик.
    typical: bool = False
    # faq — предложить готовый FAQ-ответ, llm — сгенерировать ответ большой моделью.
    mode: Literal["faq", "llm"] = "faq"
    draft: str = Field(default="", repr=False)
    remark: str = Field(default="", repr=False)
    faq_tried: bool = False


class DraftJob(BaseModel):
    request_id: UUID
    context: DraftContext = Field(repr=False)


class JobResult(BaseModel):
    request_id: UUID
    outcome: Outcome
    verified: bool = Field(default=False, strict=True)
    text: str = Field(default="", repr=False)
