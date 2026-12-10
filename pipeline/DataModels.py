from enum import Enum
from datetime import datetime
from typing import Optional
from uuid import UUID

from pydantic import AwareDatetime, BaseModel, Field


READY_FOR_PROCESSING = "ready_for_processing"


# Enums
class Channel(str, Enum):
    APP_CHAT = "app_chat"
    WEB_CHAT = "web_chat"
    EMAIL = "email"
    WEB_FORM = "web_form"
    MESSENGER = "messenger"

class ClientSegment(str, Enum):
    MASS = "mass"
    MASS_AFFLUENT = "mass_affluent"
    PREMIUM = "premium"
    PRIVATE = "private"
    SME = "sme"

class Complexity(str, Enum):
    SIMPLE = "simple"
    COMPLEX = "complex"
    ESCALATION = "escalation"

class Priority(str, Enum):
    LOW = "low"
    NORMAL = "normal"
    HIGH = "high"
    CRITICAL = "critical"

class ResolutionType(str, Enum):
    AUTO = "auto"
    L2 = "l2"
    ESCALATED = "escalated"

class EscalationReason(str, Enum):
    EMPTY_MESSAGE = "empty_message"
    SPAM = "spam"
    UNSUPPORTED_LANGUAGE = "unsupported_language"
    TOXIC_CONTENT = "toxic_content"
    SENSITIVE_DATA = "sensitive_data"
    FINANCIAL_ACTION = "financial_action"      # Возвраты, блокировки, смена тарифа/лимитов
    COMPLAINT_OR_LEGAL = "complaint_or_legal"  # Жалобы, угрозы, претензии
    FRAUD_OR_SECURITY = "fraud_or_security"    # Мошенничество, утеря карты
    PROMPT_INJECTION = "prompt_injection"      # Попытка инъекции
    LOW_CONFIDENCE = "low_confidence"          # Низкая уверенность классификатора или RAG
    VIP_OR_LARGE_AMOUNT = "vip_or_large_amount"# Сегмент VIP/Private или крупная сумма
    OUT_OF_DOMAIN = "out_of_domain"            # Вне банковской таксономии
    ATTACHMENT_REQUIRED = "attachment_required"# Смысл скрыт во вложении
    SYSTEM_FALLBACK = "system_fallback"        # Сбой внутренних сервисов


# Entities
class AttachmentMeta(BaseModel):
    filename: str
    mime_type: str
    size_bytes: int
    has_extracted_text: bool = False
    extracted_text: Optional[str] = None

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
    client_name: Optional[str] = None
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


class AgentState(BaseModel):
    request_id: str
    thread_id: UUID
    channel: Channel
    client_id: str
    attachments_meta: list[AttachmentMeta] = Field(repr=False)
    timestamp: AwareDatetime
    history: list[HistoryMessage] = Field(repr=False)
    text_raw: str = Field(repr=False)
    text_model: str = Field(repr=False)
    text_l2: str | None = Field(default=None, repr=False)
    mask_map: dict[str, str] = Field(repr=False)
    crm_context: CRMClientContext
    crm_degraded: bool = False
    decision: str
    reasons: list[str]
