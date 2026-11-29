import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated
from uuid import UUID

from fastapi import Body, FastAPI, HTTPException, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.openapi.models import Example
from fastapi.responses import JSONResponse

from .history import SQLiteHistory, ThreadNotFound
from .schemas import (
    AcceptedMessage,
    ErrorResponse,
    FieldValidationError,
    IncomingMessage,
    InvalidRequestResponse,
)
from .service import IntakeService


MESSAGE_EXAMPLES: dict[str, Example] = {
    "new_thread": {
        "summary": "Новое сообщение",
        "value": {
            "text": "Как посмотреть начисления? Мой email demo@example.test",
            "channel": "web_chat",
            "client_id": "demo-client",
            "attachments_meta": [],
            "timestamp": "2026-11-26T12:30:00+03:00",
        },
    },
}


def create_app(database_path: Path) -> FastAPI:
    history = SQLiteHistory(database_path)
    service = IntakeService(history)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        history.initialize()
        yield

    app = FastAPI(title="Assistant Message Intake", version="0.1.1", lifespan=lifespan)

    @app.exception_handler(RequestValidationError)
    async def invalid_request(_: Request, error: RequestValidationError) -> JSONResponse:
        response = InvalidRequestResponse(
            detail=[
                FieldValidationError(loc=issue["loc"], msg=issue["msg"], type=issue["type"])
                for issue in error.errors()
            ]
        )
        return JSONResponse(status_code=422, content=response.model_dump(mode="json"))

    @app.post(
        "/v1/messages",
        status_code=status.HTTP_201_CREATED,
        summary="Принять сообщение",
        response_description="Сообщение принято",
        responses={
            404: {"model": ErrorResponse, "description": "Диалог недоступен или не найден"},
            422: {"model": InvalidRequestResponse, "description": "Ошибка во входных данных"},
        },
    )
    def accept_message(
        message: Annotated[IncomingMessage, Body(openapi_examples=MESSAGE_EXAMPLES)],
    ) -> AcceptedMessage:
        try:
            state = service.accept(message)
        except ThreadNotFound as error:
            raise HTTPException(status_code=404, detail="Thread not found") from error

        return AcceptedMessage(
            request_id=UUID(state.request_id),
            thread_id=state.thread_id,
            decision=state.decision,
            reasons=state.reasons,
        )

    return app


app = create_app(Path(os.environ.get("AGENT_DB_PATH", "data/agent.sqlite3")))
