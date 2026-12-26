import os
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from hmac import compare_digest
from pathlib import Path
from typing import Annotated, Any
from uuid import UUID

from fastapi import Body, FastAPI, HTTPException, Query, Request, Response, status
from fastapi.concurrency import run_in_threadpool
from fastapi.exceptions import RequestValidationError
from fastapi.openapi.models import Example
from fastapi.responses import FileResponse, JSONResponse
from pipeline.DataModels import Channel, ResolutionType, Stage
from pipeline.knowledge_documents import DOCUMENT_TITLES
from pipeline.l2.openrouter import draft_generator_from_env
from pipeline.llm_queue.store import JobStore
from pipeline.orchestrator.build import build_graph
from pipeline.orchestrator.classification import KeywordClassifier
from pipeline.orchestrator.traces import TraceRepository

from .batch import BatchProcessor, BatchRequest, BatchResponse, BatchTooLarge
from .batch_profiles import BatchProfiles
from .cabinet import (
    OperatorDesk,
    OperatorReplyRequest,
    OperatorStat,
    OperatorTickets,
    ReplyConflict,
)
from .crm import MockCRM
from .gateways import CHANNEL_GATEWAYS
from .history import SQLiteHistory, ThreadNotFound
from .llm import LLMClient
from .ml_safety import configured_runtime
from .replies import client_reply, reply_sources
from .schemas import (
    AcceptedMessage,
    ChannelAcceptedMessage,
    ChannelMessagePayload,
    CRMReadResponse,
    ErrorResponse,
    FeedbackPayload,
    FeedbackResponse,
    FieldValidationError,
    IncomingMessage,
    InvalidRequestResponse,
    TraceResponse,
)
from .service import IntakeService
from .sessions import RequestConflict, Sessions
from .tickets import (
    EscalateTicketRequest,
    RouteTicketRequest,
    TicketCreate,
    TicketNotFound,
    TicketRecord,
    TicketRepository,
    TicketTools,
)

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


def create_app(
    database_path: Path,
    crm_client: MockCRM | None = None,
    *,
    profile: str | None = None,
    allow_demo_auto: bool = True,
) -> FastAPI:
    history = SQLiteHistory(database_path)
    tickets = TicketRepository(database_path)
    traces = TraceRepository(database_path)
    crm = crm_client or MockCRM()
    profile = profile or os.environ.get("AGENT_PROFILE", "development")
    if profile not in {"development", "production", "stub"}:
        raise ValueError("Некорректный AGENT_PROFILE")
    classifier = None
    llm_client = None
    safety_mode = "rules_only" if profile == "stub" else None
    if profile == "production":
        from pipeline.classification.model import SklearnClassifier

        artifact = os.environ.get("CLASSIFIER_ARTIFACT")
        if (
            not artifact
            or os.environ.get("AGENT_RETRIEVAL_MODEL") not in {"bge", "user2"}
            or os.environ.get("AGENT_GROUNDING", "1") != "1"
            or os.environ.get("AGENT_SAFETY_MODE", "required") != "required"
        ):
            raise ValueError(
                "Для рабочего профиля необходимы классификатор, BGE или USER2, "
                "проверка опоры и ML-безопасность"
            )
        classifier = SklearnClassifier(Path(artifact))
        llm_client = LLMClient.from_env()
    retrieval = None
    index_path = os.environ.get("AGENT_RETRIEVAL_INDEX")
    model_name = os.environ.get("AGENT_RETRIEVAL_MODEL")
    if model_name or index_path:
        # Базовый Docker-образ API работает без ML-зависимостей.
        from pipeline.retrieval.chunks import DEFAULT_SOURCE
        from pipeline.retrieval.config import INDEX_PATHS, create_encoder
        from pipeline.retrieval.index import HybridSearch

        # Старые запуски с одним AGENT_RETRIEVAL_INDEX используют индекс E5-small.
        name = model_name or "small"
        if name not in INDEX_PATHS:
            raise ValueError(
                f"Неизвестная модель поиска {name!r}. Доступны {', '.join(INDEX_PATHS)}."
            )
        path = Path(index_path) if index_path else INDEX_PATHS[name]
        if not path.is_file():
            raise ValueError(f"Индекс {path} не найден. Соберите его для модели {name}.")
        retrieval = HybridSearch(DEFAULT_SOURCE, path, create_encoder(name))
    reranker = None
    answerability = None
    grounding = os.environ.get("AGENT_GROUNDING", "1" if retrieval is not None else "0")
    if grounding not in {"0", "1"}:
        raise ValueError("AGENT_GROUNDING должен быть 0 или 1")
    if grounding == "1":
        if retrieval is None:
            raise ValueError("AGENT_GROUNDING=1 требует включённого поиска")
        from pipeline.retrieval.answerability import create_answerability
        from pipeline.retrieval.reranker import EnglishRussianMiniLMReranker

        reranker = EnglishRussianMiniLMReranker()
        answerability = create_answerability(retrieval.encoder)
    retrieval_version = os.environ.get("AGENT_RETRIEVAL_VERSION", "1.0")
    l2_draft_generator = draft_generator_from_env()
    # REDIS_URL включает очередь только вместе с явно выбранным OpenRouter.
    redis_url = os.environ.get("REDIS_URL", "").strip()
    if redis_url:
        if l2_draft_generator is None:
            raise ValueError(
                "Очередям REDIS_URL нужна нейросеть: задайте L2_DRAFT_PROVIDER=openrouter"
            )
        from pipeline.llm_queue.models import ModelSettings

        try:
            model_settings = ModelSettings.from_env()
        except ValueError as error:
            raise ValueError(
                "Очередям REDIS_URL нужны модели OpenRouter: OPENROUTER_API_KEY, "
                "OPENROUTER_BASE_URL, SUMMARY_MODEL и GENERATION_MODELS"
            ) from error
        model_settings.warn_if_decision_is_unusual()
    jobs = JobStore(database_path)
    dispatcher = None
    if redis_url:
        from pipeline.llm_queue.dispatcher import Dispatcher

        try:
            dispatcher = Dispatcher.from_url(redis_url, jobs)
        except ValueError:
            raise ValueError("Некорректный REDIS_URL для очереди L2") from None
    graph = build_graph(
        history=history,
        crm=crm,
        tickets=tickets,
        classifier=KeywordClassifier() if profile == "stub" else classifier,
        retrieval=retrieval,
        reranker=reranker,
        answerability=answerability,
        retrieval_version=retrieval_version,
        auto_enabled=profile == "production" or (profile == "development" and allow_demo_auto),
        safety_mode=safety_mode,
        l2_draft_generator=l2_draft_generator,
        llm_jobs=jobs if dispatcher is not None else None,
    )
    runtime = configured_runtime(safety_mode)
    sessions = Sessions(database_path)
    service = IntakeService(history, crm, graph=graph, traces=traces, sessions=sessions)
    ticket_tools = TicketTools(tickets)
    desk = OperatorDesk(database_path)
    profile_path = os.environ.get("AGENT_BATCH_PROFILE_CSV")
    profiles = BatchProfiles.load(Path(profile_path)) if profile_path else None
    batch = BatchProcessor(service, profiles)
    llm_active = False

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncGenerator[None]:
        nonlocal llm_active
        if runtime is not None and not runtime.initialize() and profile == "production":
            raise RuntimeError("Required ML safety models failed to initialize")
        if llm_client is not None:
            llm_client.verify_model()
            llm_active = True
        history.initialize()
        tickets.initialize()
        traces.initialize()
        sessions.initialize()
        desk.initialize()
        jobs.initialize()
        if dispatcher is not None:
            dispatcher.start()
        yield
        if dispatcher is not None:
            dispatcher.stop()

    app = FastAPI(title="Assistant Message Intake", version="0.1.1", lifespan=lifespan)
    app.state.intake_service = service
    app.state.ticket_repository = tickets
    app.state.trace_repository = traces
    operator_token = os.environ.get("AGENT_OPERATOR_TOKEN", "").strip()

    def can_read_draft(request: Request) -> bool:
        supplied = request.headers.get("Authorization", "")
        return bool(
            operator_token
            and compare_digest(supplied.encode(), f"Bearer {operator_token}".encode())
        )

    def ticket_response(ticket: TicketRecord, request: Request) -> TicketRecord:
        if can_read_draft(request):
            return ticket
        update: dict[str, object] = {"draft": ""}
        trace = traces.get(ticket.request_id)
        if (trace and trace.decision == ResolutionType.L2) or (
            trace is None
            and ticket.queue != "human_review"
            and ticket.status not in {"auto-resolved", "queued"}
        ):
            update.update(client_id="", summary="", entities={})
        return ticket.model_copy(update=update)

    @app.get("/healthz", include_in_schema=False)
    def healthcheck() -> dict[str, str | bool | None]:
        if profile == "development":
            return {"status": "ok"}
        return {
            "status": "ok",
            "profile": profile,
            "classifier": "sklearn" if classifier is not None else "keyword_stub",
            "model_version": classifier.model_version if classifier is not None else "keyword_stub",
            "retrieval_model": (model_name or "small") if retrieval is not None else None,
            "grounding": grounding == "1",
            "retrieval_version": retrieval_version if retrieval is not None else None,
            "llm_status": "active" if llm_active else "disabled",
            "llm_model": llm_client.model if llm_client is not None else None,
        }

    @app.get("/readyz", include_in_schema=False)
    def readiness() -> JSONResponse:
        ready = runtime is None or runtime.ready
        return JSONResponse(
            status_code=200 if ready else 503,
            content={
                "status": "ok" if ready else "unavailable",
                "safety_mode": "rules_only" if runtime is None else "required",
            },
        )

    @app.get("/v1/documents/{document_key}", response_class=FileResponse, include_in_schema=False)
    def read_knowledge_document(document_key: str, version: str = "1.0") -> FileResponse:
        if document_key not in DOCUMENT_TITLES or version != "1.0":
            raise HTTPException(status_code=404, detail="Document version not found")
        document = Path(__file__).resolve().parents[1] / f"static/{document_key}-v1.0.html"
        return FileResponse(
            document,
            media_type="text/html",
            headers={
                "Cache-Control": "no-cache",
                "X-Content-Type-Options": "nosniff",
                "Content-Security-Policy": "default-src 'none'; style-src 'unsafe-inline'; font-src data:; img-src data:; base-uri 'none'; frame-ancestors 'none'",
            },
        )

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request: Request, error: RequestValidationError) -> JSONResponse:
        issues = error.errors()
        if (
            len(issues) == 1
            and issues[0]["loc"] == ("body", "text")
            and issues[0]["type"] == "string_too_long"
            and isinstance(error.body, dict)
            and error.body.get("request_id") is not None
        ):
            try:
                replay = await run_in_threadpool(replay_long_message, request, error.body)
            except RequestConflict:
                pass  # Unknown IDs and mismatched replays get the same length error.
            except HTTPException as failure:
                return JSONResponse(
                    status_code=failure.status_code,
                    content={"detail": failure.detail},
                    headers=failure.headers,
                )
            else:
                if replay is not None:
                    return JSONResponse(
                        status_code=status.HTTP_201_CREATED,
                        content=replay.model_dump(mode="json", exclude_none=True),
                    )
        response = InvalidRequestResponse(
            detail=[
                FieldValidationError(loc=issue["loc"], msg=issue["msg"], type=issue["type"])
                for issue in issues
            ]
        )
        return JSONResponse(status_code=422, content=response.model_dump(mode="json"))

    @app.exception_handler(RequestConflict)
    async def request_conflict(_: Request, __: RequestConflict) -> JSONResponse:
        return JSONResponse(status_code=409, content={"detail": "Request ID already in use"})

    @app.post(
        "/v1/messages",
        status_code=status.HTTP_201_CREATED,
        response_model_exclude_none=True,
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

        assert state.thread_id is not None  # IntakeService validates this invariant.
        job_status = jobs.status(UUID(state.request_id))
        return AcceptedMessage(
            request_id=UUID(state.request_id),
            thread_id=state.thread_id,
            decision=state.decision,
            reasons=state.reasons,
            clarification=state.clarification,
            reply=client_reply(state),
            sources=reply_sources(state),
            ticket_id=state.ticket_id if job_status is not None else None,
            status=job_status,
        )

    @app.post(
        "/v1/channels/{channel}/messages",
        status_code=status.HTTP_201_CREATED,
        response_model=ChannelAcceptedMessage,
        response_model_exclude_none=True,
        summary="Принять сообщение через шлюз канала",
        responses={
            404: {"model": ErrorResponse, "description": "Диалог недоступен или не найден"},
            422: {"model": InvalidRequestResponse, "description": "Ошибка во входных данных"},
        },
    )
    def accept_channel_message(
        channel: Channel, payload: ChannelMessagePayload
    ) -> ChannelAcceptedMessage:
        return accept_from_channel(normalize_channel_message(channel, payload))

    def normalize_channel_message(
        channel: Channel, payload: ChannelMessagePayload
    ) -> IncomingMessage:
        if payload.channel is not None and payload.channel != channel:
            raise HTTPException(status_code=422, detail="Channel does not match the endpoint")
        return CHANNEL_GATEWAYS[channel].normalize(
            payload.model_dump(mode="json", exclude_none=True)
        )

    def accept_from_channel(message: IncomingMessage) -> ChannelAcceptedMessage:
        try:
            state = service.accept(message)
        except ThreadNotFound as error:
            raise HTTPException(status_code=404, detail="Thread not found") from error
        assert state.thread_id is not None  # IntakeService validates this invariant.
        return ChannelAcceptedMessage(
            request_id=UUID(state.request_id),
            thread_id=state.thread_id,
            decision=state.decision,
            reasons=state.reasons,
            clarification=state.clarification,
            channel=state.channel,
            reply=client_reply(state),
            sources=reply_sources(state),
            ticket_id=state.ticket_id,
            ticket_queue=state.ticket_queue,
            status=jobs.status(UUID(state.request_id)),
        )

    def replay_long_message(request: Request, body: dict[str, Any]) -> AcceptedMessage | None:
        # Validate and normalize the other fields as usual, then restore the exact text
        # for the existing-session fingerprint check in IntakeService.
        endpoint = request.scope.get("endpoint")
        fields = {**body, "text": ""}
        update = {"text": body["text"]}
        if endpoint is accept_message:
            message = IncomingMessage.model_validate(fields)
            return accept_message(message.model_copy(update=update))
        if endpoint is accept_channel_message:
            payload = ChannelMessagePayload.model_validate(fields)
            message = normalize_channel_message(Channel(request.path_params["channel"]), payload)
            return accept_from_channel(message.model_copy(update=update))
        return None

    @app.put("/v1/requests/{request_id}/feedback", response_model=FeedbackResponse)
    def save_feedback(request_id: UUID, payload: FeedbackPayload) -> FeedbackResponse:
        try:
            thread_id = history.feedback(request_id, payload.client_id, payload.rating)
        except ThreadNotFound as error:
            raise HTTPException(status_code=404, detail="Request not found") from error
        return FeedbackResponse(request_id=request_id, thread_id=thread_id, rating=payload.rating)

    @app.get("/v1/crm/{client_id}", response_model=CRMReadResponse, summary="Получить контекст CRM")
    def read_crm_context(client_id: str) -> CRMReadResponse:
        context, crm_degraded = crm.get_context(client_id)
        return CRMReadResponse(context=context, crm_degraded=crm_degraded)

    @app.post(
        "/v1/batch",
        response_model=BatchResponse,
        summary="Принять пакет CSV или JSONL",
        responses={413: {"model": ErrorResponse, "description": "В пакете больше 500 записей"}},
    )
    def accept_batch(payload: BatchRequest) -> BatchResponse:
        try:
            return batch.process(payload)
        except BatchTooLarge as error:
            raise HTTPException(status_code=413, detail="Batch limit is 500 records") from error

    @app.post(
        "/v1/tickets",
        response_model=TicketRecord,
        summary="Создать тикет идемпотентно по request_id",
    )
    def create_ticket(payload: TicketCreate, response: Response, request: Request) -> TicketRecord:
        with sessions.lock(payload.request_id):
            result = ticket_tools.create_ticket.invoke(payload.model_dump(mode="python"))
        response.status_code = status.HTTP_201_CREATED if result.created else status.HTTP_200_OK
        return ticket_response(TicketRecord(**result.model_dump(exclude={"created"})), request)

    @app.post(
        "/v1/tickets/{request_id}/route",
        response_model=TicketRecord,
        summary="Направить тикет в продуктовую очередь",
        responses={404: {"model": ErrorResponse, "description": "Тикет не найден"}},
    )
    def route_ticket(
        request_id: UUID, payload: RouteTicketRequest, request: Request
    ) -> TicketRecord:
        try:
            return ticket_response(
                ticket_tools.route_ticket.invoke(
                    {"request_id": request_id, "product": payload.product}
                ),
                request,
            )
        except TicketNotFound as error:
            raise HTTPException(status_code=404, detail="Ticket not found") from error

    @app.post(
        "/v1/tickets/{request_id}/escalate",
        response_model=TicketRecord,
        summary="Передать тикет специалисту с причиной эскалации",
        responses={404: {"model": ErrorResponse, "description": "Тикет не найден"}},
    )
    def escalate_ticket(
        request_id: UUID, payload: EscalateTicketRequest, request: Request
    ) -> TicketRecord:
        try:
            return ticket_response(
                ticket_tools.escalate_to_human.invoke(
                    {"request_id": request_id, **payload.model_dump(mode="python")}
                ),
                request,
            )
        except TicketNotFound as error:
            raise HTTPException(status_code=404, detail="Ticket not found") from error

    @app.get(
        "/v1/tickets/{request_id}",
        response_model=TicketRecord,
        summary="Получить тикет по request_id",
        responses={404: {"model": ErrorResponse, "description": "Тикет не найден"}},
    )
    def get_ticket(request_id: UUID, request: Request) -> TicketRecord:
        try:
            return ticket_response(tickets.get(request_id), request)
        except TicketNotFound as error:
            raise HTTPException(status_code=404, detail="Ticket not found") from error

    @app.post(
        "/v1/tickets/{request_id}/reply",
        response_model=TicketRecord,
        summary="Сохранить ответ оператора и закрыть тикет",
        responses={
            404: {"model": ErrorResponse, "description": "Тикет не найден"},
            409: {"model": ErrorResponse, "description": "На тикет уже ответили"},
        },
    )
    def reply_ticket(
        request_id: UUID, payload: OperatorReplyRequest, request: Request
    ) -> TicketRecord:
        try:
            desk.reply(request_id, payload.text)
        except TicketNotFound as error:
            raise HTTPException(status_code=404, detail="Ticket not found") from error
        except ReplyConflict as error:
            raise HTTPException(status_code=409, detail="Ticket is already answered") from error
        return ticket_response(tickets.get(request_id), request)

    @app.get(
        "/v1/operator/tickets",
        response_model=OperatorTickets,
        summary="Очередь обращений для кабинета оператора",
    )
    def operator_tickets(
        request: Request,
        limit: Annotated[int, Query(ge=1, le=1000)] = 300,
        client_id: Annotated[str | None, Query(min_length=1)] = None,
    ) -> OperatorTickets:
        authorized = can_read_draft(request)
        if client_id is not None and not authorized:
            raise HTTPException(status_code=403, detail="Cabinet credentials required")
        result = desk.tickets(limit, include_l2=authorized, client_id=client_id)
        if client_id is not None:
            for ticket in result.tickets:
                ticket.summary = ""
                ticket.draft = ""
                ticket.segment = None
        elif not authorized:
            for ticket in result.tickets:
                ticket.draft = ""
        return result

    @app.get(
        "/v1/operator/stats",
        response_model=list[OperatorStat],
        summary="Обращения за период для метрик кабинета",
    )
    def operator_stats(days: Annotated[int, Query(ge=1, le=90)] = 30) -> list[OperatorStat]:
        return desk.stats(days)

    @app.get(
        "/v1/requests/{request_id}/trace",
        response_model=TraceResponse,
        summary="Получить трассу прохождения графа",
        responses={404: {"model": ErrorResponse, "description": "Трасса не найдена"}},
    )
    def get_trace(request_id: UUID) -> TraceResponse:
        record = traces.get(request_id)
        if record is None:
            raise HTTPException(status_code=404, detail="Trace not found")
        l2_event = next((event for event in record.trace if event.node is Stage.L2), None)
        if l2_event is not None:
            usage = jobs.draft_usage(request_id)
            if usage is not None:
                l2_event.details.update(usage)
        return TraceResponse.model_validate(record.model_dump(mode="python"))

    return app


app = create_app(
    Path(os.environ.get("AGENT_DB_PATH", "data/agent.sqlite3")),
    profile=os.environ.get("AGENT_PROFILE", "stub"),
    allow_demo_auto=os.environ.get("AGENT_DEMO_AUTO", "0").strip() == "1",
)
