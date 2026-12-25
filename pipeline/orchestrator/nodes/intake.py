from typing import cast

from pipeline.agent_intake.history import L2Message, SQLiteHistory
from pipeline.agent_intake.safety import get_attachment_texts
from pipeline.agent_intake.tools import PrepareTextResult
from pipeline.DataModels import (
    PENDING_DECISION,
    READY_FOR_PROCESSING,
    AgentState,
    HistoryMessage,
    IncomingRequest,
)
from pipeline.orchestrator.tools import ToolBox
from pipeline.orchestrator.trace_input import anonymized_trace_text
from pydantic import JsonValue, ValidationError


class IntakeNode:
    name = "intake"
    is_stub = False
    requires = frozenset(
        {"request_id", "channel", "client_id", "attachments_meta", "timestamp", "text_raw"}
    )
    writes = frozenset(
        {
            "thread_id",
            "history",
            "is_followup",
            "text_model",
            "text_l2",
            "mask_map",
            "has_sensitive_data",
            "intake_degraded",
            "decision",
            "reasons",
        }
    )
    allowed_tools = frozenset({"prepare_text"})

    def __init__(self, history: SQLiteHistory, tools: ToolBox) -> None:
        self.history = history
        self.tools = tools

    def __call__(self, state: AgentState) -> AgentState:
        request = IncomingRequest(
            request_id=state.request_id,
            channel=state.channel,
            created_at=state.timestamp,
            client_id=state.client_id,
            text=state.text_raw,
            attachments_meta=state.attachments_meta,
        )
        attachment_texts = get_attachment_texts(request)

        try:
            source_text = state.text_raw + "".join(
                f"\n\nВложение {index}:\n{text}" for index, text in enumerate(attachment_texts, 1)
            )
            prepared = cast(
                PrepareTextResult, self.tools.invoke("prepare_text", {"text": source_text})
            )
            degraded = False
        except ValidationError, RuntimeError:
            prepared = PrepareTextResult(text_model="", text_l2="[Текст не проверен]", mask_map={})
            degraded = True

        current = HistoryMessage(
            request_id=request.request_id,
            timestamp=request.created_at,
            text_model=prepared.text_model,
        )
        l2_message = L2Message(
            text_l2=prepared.text_l2,
            mask_map=prepared.mask_map,
            decision=PENDING_DECISION,
            reasons=["request_validated"],
        )
        thread_id, history = self.history.append(
            request.client_id, state.thread_id, current, l2_message=l2_message
        )

        return state.model_copy(
            update={
                "thread_id": thread_id,
                "history": history,
                # Escalated and pending messages are excluded from model history.
                "is_followup": state.thread_id is not None,
                "text_model": prepared.text_model,
                "text_l2": prepared.text_l2,
                "mask_map": prepared.mask_map,
                "has_sensitive_data": prepared.has_sensitive_data,
                "intake_degraded": degraded,
                "decision": READY_FOR_PROCESSING,
                "reasons": ["request_validated"],
            }
        )

    def describe(self, state: AgentState) -> dict[str, JsonValue]:
        return {
            "channel": state.channel.value,
            "masked_values": len(state.mask_map),
            "attachments": len(state.attachments_meta),
            "history_turns": len(state.history),
            "text_length": len(state.text_model),
            "processing_degraded": state.intake_degraded,
            "input_snapshot": {
                "format": "banking_text_v1",
                "text": anonymized_trace_text(state.text_model),
                "available": not state.intake_degraded,
            },
        }
