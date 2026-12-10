from uuid import uuid4

from pipeline.DataModels import (
    READY_FOR_PROCESSING,
    AgentState,
    EscalationReason,
    HistoryMessage,
    IncomingRequest,
    ResolutionType,
)
from pydantic import ValidationError

from .crm import MockCRM
from .history import L2Message, SQLiteHistory
from .safety import get_attachment_texts, get_safety_reasons
from .schemas import IncomingMessage
from .tools import PREPARE_TEXT, PrepareTextResult


class IntakeService:
    def __init__(self, history: SQLiteHistory, crm: MockCRM | None = None) -> None:
        self.history = history
        self.crm = crm or MockCRM()

    def accept(self, message: IncomingMessage) -> AgentState:
        request = IncomingRequest(
            request_id=str(uuid4()),
            channel=message.channel,
            created_at=message.timestamp,
            client_id=message.client_id,
            text=message.text,
            attachments_meta=message.attachments_meta,
        )
        try:
            attachment_texts = get_attachment_texts(request)
            source_text = request.text + "".join(
                f"\n\nВложение {index}:\n{text}" for index, text in enumerate(attachment_texts, 1)
            )
            prepared_text = PREPARE_TEXT.invoke({"text": source_text})
            safety_reasons = get_safety_reasons(
                request, attachment_texts, has_sensitive_data=prepared_text.has_sensitive_data
            )
        except ValidationError, RuntimeError:
            prepared_text = PrepareTextResult(
                text_model="", text_l2="[Текст не проверен]", mask_map={}
            )
            safety_reasons = [EscalationReason.SYSTEM_FALLBACK.value]
        current = HistoryMessage(
            request_id=request.request_id,
            timestamp=request.created_at,
            text_model=prepared_text.text_model,
        )

        crm_context, crm_degraded = self.crm.get_context(request.client_id)
        reasons = safety_reasons or ["request_validated"]
        if crm_degraded:
            reasons.append("crm_degraded")
        l2_message = L2Message(
            text_l2=prepared_text.text_l2,
            mask_map=prepared_text.mask_map,
            decision=ResolutionType.ESCALATED.value if safety_reasons else READY_FOR_PROCESSING,
            reasons=reasons,
        )
        thread_id, history = self.history.append(
            request.client_id, message.thread_id, current, l2_message=l2_message
        )

        return AgentState(
            request_id=request.request_id,
            thread_id=thread_id,
            channel=request.channel,
            client_id=request.client_id,
            attachments_meta=request.attachments_meta,
            timestamp=current.timestamp,
            history=history,
            text_raw=request.text,
            text_model=current.text_model,
            text_l2=l2_message.text_l2,
            mask_map=prepared_text.mask_map,
            decision=l2_message.decision,
            reasons=reasons,
            crm_context=crm_context,
            crm_degraded=crm_degraded,
        )
