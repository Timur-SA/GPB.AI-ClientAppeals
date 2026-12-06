from uuid import uuid4

from pipeline.DataModels import AgentState, HistoryMessage, IncomingRequest

from .crm import MockCRM
from .history import SQLiteHistory
from .schemas import IncomingMessage
from .tools import MASK_CONTACTS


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
        prepared_text = MASK_CONTACTS.invoke({"text": request.text})
        current = HistoryMessage(
            request_id=request.request_id,
            timestamp=request.created_at,
            text_model=prepared_text.text_model,
        )
        thread_id, history = self.history.append(request.client_id, message.thread_id, current)
        crm_context, crm_degraded = self.crm.get_context(request.client_id)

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
            mask_map=prepared_text.mask_map,
            crm_context=crm_context,
            crm_degraded=crm_degraded,
            decision="ready_for_processing",
            reasons=["request_validated"] + (["crm_degraded"] if crm_degraded else []),
        )
