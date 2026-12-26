from hashlib import sha256
from uuid import uuid4

from pipeline.agent_intake.crm import MockCRM
from pipeline.agent_intake.history import L2Message, SQLiteHistory
from pipeline.agent_intake.schemas import IncomingMessage
from pipeline.agent_intake.sessions import Checkpoint, Sessions
from pipeline.agent_intake.tickets import TicketRepository
from pipeline.DataModels import PENDING_DECISION, AgentState, CRMClientContext, Stage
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
        sessions: Sessions | None = None,
    ) -> None:
        self.history = history
        self.crm = crm or MockCRM()
        self.graph = graph or build_graph(
            history=history,
            crm=self.crm,
            tickets=TicketRepository(history.path),
        )
        self.traces = traces
        self.sessions = sessions

    def accept(
        self,
        message: IncomingMessage,
        *,
        batch_profile: CRMClientContext | None = None,
        inline: bool = False,
    ) -> AgentState:
        if batch_profile is not None and not inline:
            raise ValueError("Trusted batch profiles require inline processing")
        if batch_profile is not None and batch_profile.client_id != message.client_id:
            raise ValueError("Batch profile belongs to a different client")
        request_id = message.request_id or uuid4()
        state = AgentState(
            request_id=str(request_id),
            thread_id=message.thread_id,
            channel=message.channel,
            client_id=message.client_id,
            attachments_meta=message.attachments_meta,
            timestamp=message.timestamp,
            history=[],
            text_raw=message.text,
            text_model="",
            mask_map={},
            batch_profile=batch_profile,
            inline=inline,
            decision=PENDING_DECISION,
            reasons=[],
        )
        if self.sessions is None:
            return self._persist(finalize(self.graph.run(state)))

        canonical = message.model_copy(update={"request_id": request_id})
        fingerprint_data = canonical.model_dump_json()
        # A queued live result must never be replayed as a completed inline response.
        # Trusted batches already have a distinct, backward-compatible fingerprint.
        if inline and batch_profile is None:
            fingerprint_data += "\ninline"
        if batch_profile is not None:
            fingerprint_data += "\n" + batch_profile.model_dump_json()
        fingerprint = sha256(fingerprint_data.encode("utf-8")).hexdigest()
        with self.sessions.lock(request_id):
            checkpoint, finished = self.sessions.open(request_id, message.client_id, fingerprint)
            if checkpoint is not None:
                state = self._restore(state, checkpoint)
            if finished:
                return state
            # После перезапуска могли измениться режим проверки или модели.
            # Повторяем проверку до продолжения незавершённых вычислений.
            if checkpoint is not None and checkpoint.next_stage in {
                Stage.CLASSIFICATION,
                Stage.MULTI_INTENT,
                Stage.RETRIEVAL,
                Stage.AUTO,
                Stage.L2,
                Stage.CLARIFY,
            }:
                state = state.model_copy(
                    update={
                        "stage": Stage.SAFETY,
                        "safety": None,
                        "classification": None,
                        "resolved_question": None,
                        "grounding": None,
                        "clarification": None,
                        "evidence_excerpt": None,
                        "retrieved_chunks": [],
                        "intents": [],
                        "trace": [
                            event
                            for event in state.trace
                            if event.node in {Stage.INTAKE, Stage.CRM}
                        ],
                    }
                )
            if checkpoint is None or checkpoint.next_stage is not None:
                state = self.graph.run(
                    state,
                    resume=checkpoint is not None,
                    save_checkpoint=self.sessions.save,
                )
            final = self._persist(finalize(state))
            self.sessions.finish(final.request_id)
            return final

    def _restore(self, original: AgentState, checkpoint: Checkpoint) -> AgentState:
        text_model, history, stored = self.history.restore(
            original.client_id, checkpoint.thread_id, original.request_id
        )
        context = None
        if checkpoint.client_segment is not None:
            context = original.batch_profile or CRMClientContext(
                client_id=original.client_id,
                client_segment=checkpoint.client_segment,
                active_products=checkpoint.active_products,
                is_enriched=not checkpoint.crm_degraded,
            )
        updates = dict(checkpoint)
        updates.pop("client_segment")
        updates.pop("active_products")
        next_stage = updates.pop("next_stage")
        return original.model_copy(
            update={
                **updates,
                "stage": next_stage or checkpoint.trace[-1].node,
                "text_model": text_model,
                "history": history,
                "is_followup": original.thread_id is not None,
                "text_l2": stored.text_l2,
                "mask_map": stored.mask_map,
                "crm_context": context,
            }
        )

    def _persist(self, final: AgentState) -> AgentState:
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
