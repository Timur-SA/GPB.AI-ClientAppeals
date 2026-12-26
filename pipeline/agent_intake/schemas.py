from datetime import date
from typing import Annotated
from uuid import UUID

from pipeline.DataModels import AttachmentMeta, Channel, CRMClientContext, TraceEvent
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, HttpUrl, StringConstraints

NonBlankString = Annotated[str, StringConstraints(strict=True, pattern=r"\S")]
MAX_MESSAGE_LENGTH = 10_000


class IncomingMessage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str = Field(
        repr=False, max_length=MAX_MESSAGE_LENGTH, description="Original message text"
    )
    channel: Channel
    client_id: NonBlankString
    attachments_meta: list[AttachmentMeta]
    timestamp: AwareDatetime
    thread_id: UUID | None = Field(default=None, description="Omit to start a new thread")
    request_id: UUID | None = Field(
        default=None, description="Reuse when retrying the same message"
    )


class ChannelMessagePayload(BaseModel):
    """Shared payload used by all five channel gateway routes."""

    model_config = ConfigDict(extra="forbid")

    text: str = Field(
        repr=False, max_length=MAX_MESSAGE_LENGTH, description="Original message text"
    )
    client_id: NonBlankString
    attachments_meta: list[AttachmentMeta]
    timestamp: AwareDatetime
    thread_id: UUID | None = Field(default=None, description="Omit to start a new thread")
    request_id: UUID | None = Field(
        default=None, description="Reuse when retrying the same message"
    )
    channel: Channel | None = None


class ReplySource(BaseModel):
    chunk_id: str
    document_name: str
    section: str
    version: str
    effective_date: date
    source_url: HttpUrl
    excerpt: str


class AcceptedMessage(BaseModel):
    request_id: UUID
    thread_id: UUID
    decision: str
    reasons: list[str]
    clarification: str | None = None
    reply: str
    sources: list[ReplySource] = Field(default_factory=list)
    ticket_id: UUID | None = None
    status: str | None = Field(
        default=None, description="queued, пока ответ или черновик готовит нейросеть"
    )


class ChannelAcceptedMessage(AcceptedMessage):
    channel: Channel
    ticket_queue: str | None = None


class FeedbackPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    client_id: NonBlankString
    rating: int = Field(strict=True, ge=1, le=5)


class FeedbackResponse(BaseModel):
    request_id: UUID
    thread_id: UUID
    rating: int


class CRMReadResponse(BaseModel):
    context: CRMClientContext
    crm_degraded: bool


class TraceResponse(BaseModel):
    request_id: UUID
    thread_id: UUID
    decision: str
    reasons: list[str]
    trace: list[TraceEvent]


class ErrorResponse(BaseModel):
    detail: str


class FieldValidationError(BaseModel):
    loc: list[str | int]
    msg: str
    type: str


class InvalidRequestResponse(BaseModel):
    detail: list[FieldValidationError]
