from datetime import datetime
from enum import StrEnum
from typing import Literal
from uuid import UUID

from pipeline.answers import VerifiedAnswer
from pipeline.retrieval.chunks import SearchResult
from pydantic import AwareDatetime, BaseModel, Field, JsonValue

READY_FOR_PROCESSING = "ready_for_processing"
PENDING_DECISION = "pending"


# Enums
class Channel(StrEnum):
    APP_CHAT = "app_chat"
    WEB_CHAT = "web_chat"
    EMAIL = "email"
    WEB_FORM = "web_form"
    MESSENGER = "messenger"


class ClientSegment(StrEnum):
    UNKNOWN = "unknown"
    MASS = "mass"
    MASS_AFFLUENT = "mass_affluent"
    PREMIUM = "premium"
    PRIVATE = "private"
    SME = "sme"


class Complexity(StrEnum):
    SIMPLE = "simple"
    COMPLEX = "complex"
    ESCALATION = "escalation"


class Priority(StrEnum):
    LOW = "low"
    NORMAL = "normal"
    HIGH = "high"
    CRITICAL = "critical"


class Sentiment(StrEnum):
    NEGATIVE = "negative"
    NEUTRAL = "neutral"
    POSITIVE = "positive"
    UNKNOWN = "unknown"


class ResolutionType(StrEnum):
    AUTO = "auto"
    CLARIFY = "clarify"
    L2 = "l2"
    ESCALATED = "escalated"


ACCEPTED_DECISIONS = frozenset(
    {
        ResolutionType.AUTO.value,
        ResolutionType.L2.value,
        ResolutionType.CLARIFY.value,
        READY_FOR_PROCESSING,
    }
)


class Stage(StrEnum):
    INTAKE = "intake"
    CRM = "crm"
    SAFETY = "safety"
    CLASSIFICATION = "classification"
    MULTI_INTENT = "multi_intent"
    RETRIEVAL = "retrieval"
    CLARIFY = "clarify"
    AUTO = "auto"
    L2 = "l2"
    ESCALATED = "escalated"


class EscalationReason(StrEnum):
    EMPTY_MESSAGE = "empty_message"
    SPAM = "spam"
    UNSUPPORTED_LANGUAGE = "unsupported_language"
    TOXIC_CONTENT = "toxic_content"
    SENSITIVE_DATA = "sensitive_data"
    FINANCIAL_ACTION = "financial_action"  # Возвраты, блокировки, смена тарифа/лимитов
    COMPLAINT_OR_LEGAL = "complaint_or_legal"  # Жалобы, угрозы, претензии
    FRAUD_OR_SECURITY = "fraud_or_security"  # Мошенничество, утеря карты
    PROMPT_INJECTION = "prompt_injection"  # Попытка инъекции
    LOW_CONFIDENCE = "low_confidence"  # Низкая уверенность классификатора или RAG
    VIP_OR_LARGE_AMOUNT = "vip_or_large_amount"  # Сегмент VIP/Private или крупная сумма
    OUT_OF_DOMAIN = "out_of_domain"  # Вне банковской таксономии
    ATTACHMENT_REQUIRED = "attachment_required"  # Смысл скрыт во вложении
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
    SYSTEM_FALLBACK = "system_fallback"  # Сбой внутренних сервисов


# Entities
class AttachmentMeta(BaseModel):
    filename: str
    mime_type: str
    size_bytes: int
    has_extracted_text: bool = False
    extracted_text: str | None = None


class IncomingRequest(BaseModel):
    request_id: str
    channel: Channel
    created_at: datetime
    client_id: str
    text: str
    attachments_meta: list[AttachmentMeta] = Field(default_factory=list)


class CRMOpenTicket(BaseModel):
    ticket_id: str
    subject: str
    product: str
    status: str


class CRMRecentAppeal(BaseModel):
    request_id: str
    timestamp: AwareDatetime
    summary: str


class CRMClientContext(BaseModel):
    client_id: str
    client_name: str | None = None
    client_segment: ClientSegment = ClientSegment.MASS
    tenure_months: int = 0
    active_products: list[str] = Field(default_factory=list)
    open_tickets: list[CRMOpenTicket] = Field(default_factory=list)
    open_tickets_count: int = 0
    recent_requests_summary: list[str] = Field(default_factory=list)
    latest_appeals: list[CRMRecentAppeal] = Field(default_factory=list)
    is_enriched: bool = True  # False, если CRM ответила таймаутом (Circuit Breaker)


class HistoryMessage(BaseModel):
    request_id: str
    timestamp: AwareDatetime
    text_model: str = Field(repr=False)
    awaiting_clarification: bool = False


class SafetyVerdict(BaseModel):
    reasons: list[EscalationReason] = Field(default_factory=list)

    @property
    def blocks(self) -> bool:
        return bool(self.reasons)


class Classification(BaseModel):
    category: str
    subcategory: str | None = None
    complexity: Complexity
    priority: Priority
    sentiment: Sentiment = Sentiment.UNKNOWN
    confidence: float = Field(ge=0, le=1)
    taxonomy_valid: bool = True
    source: str = "unknown"


class IntentResult(BaseModel):
    """Результат обработки одного вопроса из мультиинтентного обращения."""

    index: int
    text_l2: str = Field(default="", repr=False)
    classification: Classification | None = None
    decision: str
    reasons: list[str] = Field(default_factory=list)
    grounding: Literal["supported", "clarify", "unsupported"] | None = None
    answer: VerifiedAnswer | None = Field(default=None, repr=False)
    clarification: str | None = None
    evidence_excerpt: str | None = Field(default=None, repr=False)
    retrieved_chunks: list[SearchResult] = Field(default_factory=list, repr=False)


class TraceStatus(StrEnum):
    OK = "ok"
    ERROR = "error"


class TraceEvent(BaseModel):
    node: Stage
    status: TraceStatus = TraceStatus.OK
    edge: Stage | None = None
    started_at: AwareDatetime
    duration_ms: float
    is_stub: bool = False
    details: dict[str, JsonValue] = Field(default_factory=dict)


class AgentState(BaseModel):
    request_id: str
    thread_id: UUID | None = None
    channel: Channel
    client_id: str
    attachments_meta: list[AttachmentMeta] = Field(repr=False)
    timestamp: AwareDatetime
    history: list[HistoryMessage] = Field(repr=False)
    is_followup: bool = Field(default=False, exclude=True)
    text_raw: str = Field(repr=False)
    text_model: str = Field(repr=False)
    text_l2: str | None = Field(default=None, repr=False)
    mask_map: dict[str, str] = Field(repr=False)
    has_sensitive_data: bool = False
    intake_degraded: bool = False
    crm_context: CRMClientContext | None = None
    batch_profile: CRMClientContext | None = Field(default=None, repr=False, exclude=True)
    # Пакетный прогон ждёт полный результат и не пользуется очередями.
    inline: bool = Field(default=False, repr=False, exclude=True)
    crm_degraded: bool = False
    safety: SafetyVerdict | None = None
    classification: Classification | None = None
    resolved_question: str | None = Field(default=None, repr=False)
    grounding: Literal["supported", "clarify", "unsupported"] | None = None
    clarification: str | None = None
    evidence_excerpt: str | None = Field(default=None, repr=False)
    answer: VerifiedAnswer | None = Field(default=None, repr=False)
    reply_verified: bool = False
    reply_sent: bool = False
    cache_hit: bool = False
    cache_layer: str | None = None
    retrieved_chunks: list[SearchResult] = Field(default_factory=list, repr=False)
    intents: list[IntentResult] = Field(default_factory=list, repr=False)
    ticket_id: UUID | None = None
    ticket_queue: str | None = None
    ticket_status: str | None = None
    decision: str
    reasons: list[str]
    stage: Stage = Stage.INTAKE
    trace: list[TraceEvent] = Field(default_factory=list, repr=False)
