from uuid import uuid4

from pipeline.agent_intake.crm import MockCRM
from pipeline.agent_intake.history import L2Message, SQLiteHistory
from pipeline.agent_intake.schemas import IncomingMessage
from pipeline.agent_intake.tickets import TicketRepository
from pipeline.DataModels import PENDING_DECISION, AgentState
from pipeline.orchestrator.build import build_graph
from pipeline.orchestrator.engine import Graph
from pipeline.orchestrator.finalize import assert_consistent, finalize
from pipeline.orchestrator.traces import TraceRepository


class IntakeService:
    def __init__(
        self,
        history: SQLiteHistory,
        crm: MockCRM | None = None,
        *,
        graph: Graph | None = None,
        traces: TraceRepository | None = None,
    ) -> None:
        self.history = history
        self.crm = crm or MockCRM()
        self.graph = graph or build_graph(
            history=history,
            crm=self.crm,
            tickets=TicketRepository(history.path),
        )
        self.traces = traces

    def accept(self, message: IncomingMessage) -> AgentState:
        state = AgentState(
            request_id=str(uuid4()),
            thread_id=message.thread_id,
            channel=message.channel,
            client_id=message.client_id,
            attachments_meta=message.attachments_meta,
            timestamp=message.timestamp,
            history=[],
            text_raw=message.text,
            text_model="",
            mask_map={},
            decision=PENDING_DECISION,
            reasons=[],
        )
        final = finalize(self.graph.run(state))
        if final.thread_id is None:
            raise RuntimeError("intake node did not resolve thread_id")

        l2_message = L2Message(
            text_l2=final.text_l2 or "",
            mask_map=final.mask_map,
            decision=final.decision,
            reasons=final.reasons,
        )
        assert_consistent(final, stored=l2_message)
        self.history.update_l2(final.request_id, l2_message)
        if self.traces is not None:
            self.traces.save(final)
        return final
