from typing import Annotated
from uuid import UUID

from pipeline.DataModels import AttachmentMeta, Channel, CRMClientContext, TraceEvent
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, StringConstraints

NonBlankString = Annotated[str, StringConstraints(strict=True, pattern=r"\S")]


class IncomingMessage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str = Field(repr=False, description="Original message text")
    channel: Channel
    client_id: NonBlankString
    attachments_meta: list[AttachmentMeta]
    timestamp: AwareDatetime
    thread_id: UUID | None = Field(default=None, description="Omit to start a new thread")


class ChannelMessagePayload(BaseModel):
    """Shared payload used by all five channel gateway routes."""

    model_config = ConfigDict(extra="forbid")

    text: str = Field(repr=False, description="Original message text")
    client_id: NonBlankString
    attachments_meta: list[AttachmentMeta]
    timestamp: AwareDatetime
    thread_id: UUID | None = Field(default=None, description="Omit to start a new thread")


class AcceptedMessage(BaseModel):
    request_id: UUID
    thread_id: UUID
    decision: str
    reasons: list[str]
    clarification: str | None = None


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
