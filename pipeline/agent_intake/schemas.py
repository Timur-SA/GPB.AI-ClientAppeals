from typing import Annotated
from uuid import UUID

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, StringConstraints

from pipeline.DataModels import AttachmentMeta, Channel


NonBlankString = Annotated[str, StringConstraints(strict=True, pattern=r"\S")]


class IncomingMessage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str = Field(repr=False, description="Original message text")
    channel: Channel
    client_id: NonBlankString
    attachments_meta: list[AttachmentMeta]
    timestamp: AwareDatetime
    thread_id: UUID | None = Field(default=None, description="Omit to start a new thread")


class AcceptedMessage(BaseModel):
    request_id: UUID
    thread_id: UUID
    decision: str
    reasons: list[str]


class ErrorResponse(BaseModel):
    detail: str


class FieldValidationError(BaseModel):
    loc: list[str | int]
    msg: str
    type: str


class InvalidRequestResponse(BaseModel):
    detail: list[FieldValidationError]
