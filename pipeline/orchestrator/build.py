from functools import partial
from typing import TYPE_CHECKING, Any

from pipeline.agent_intake.delivery import ReplySender, send_reply_tool
from pipeline.agent_intake.history import SQLiteHistory
from pipeline.agent_intake.ml_safety import configured_runtime
from pipeline.agent_intake.tickets import TicketRepository, TicketTools
from pipeline.agent_intake.tools import PREPARE_TEXT, Tool
from pipeline.classification.factory import default_classifier
from pipeline.DataModels import Stage
from pipeline.l2.briefing import DraftGenerator
from pipeline.llm_queue.store import JobStore
from pipeline.orchestrator.classification import Classifier
from pipeline.orchestrator.engine import Graph
from pipeline.orchestrator.nodes import (
    AutoNode,
    ClassificationNode,
    CrmNode,
    EscalatedNode,
    IntakeNode,
    L2Node,
    MultiIntentNode,
    RetrievalNode,
    SafetyNode,
)
from pipeline.orchestrator.nodes.resolution import ClarifyNode
from pipeline.orchestrator.policy import resolve
from pipeline.orchestrator.splitting import Splitter, default_splitter
from pipeline.orchestrator.tools import (
    ToolRegistry,
    classify_tool,
    enrich_client_tool,
    safety_tool,
    search_tool,
)
from pipeline.retrieval.answerability import Answerability
from pipeline.retrieval.reranker import Reranker

if TYPE_CHECKING:
    from pipeline.retrieval.index import HybridSearch

EDGES = {
    Stage.INTAKE: frozenset({Stage.CRM, Stage.ESCALATED}),
    Stage.CRM: frozenset({Stage.SAFETY, Stage.ESCALATED}),
    Stage.SAFETY: frozenset({Stage.CLASSIFICATION, Stage.ESCALATED}),
    Stage.CLASSIFICATION: frozenset({Stage.AUTO, Stage.L2, Stage.ESCALATED}),
    Stage.AUTO: frozenset(),
    Stage.L2: frozenset(),
    Stage.ESCALATED: frozenset(),
}


def build_graph(
    *,
    history: SQLiteHistory,
    crm: Any,
    tickets: TicketRepository,
    classifier: Classifier | None = None,
    retrieval: HybridSearch | None = None,
    retrieval_version: str = "1.0",
    reranker: Reranker | None = None,
    answerability: Answerability | None = None,
    auto_enabled: bool = True,
    safety_mode: str | None = None,
    splitter: Splitter | None = None,
    l2_draft_generator: DraftGenerator | None = None,
    llm_jobs: JobStore | None = None,
) -> Graph:
    if (reranker is not None or answerability is not None) and retrieval is None:
        raise ValueError("Для проверки источников нужен индекс поиска")
    if (reranker is None) != (answerability is None):
        raise ValueError("Реранкер и проверка опоры должны быть настроены вместе")
    selected_splitter = splitter or default_splitter()
    ticket_tools = TicketTools(tickets, automatic=True)
    reply_sender = ReplySender(tickets.path)
    reply_sender.initialize()
    tools: dict[str, Tool[Any, Any]] = {
        "prepare_text": PREPARE_TEXT,
        "detect_safety_issues": safety_tool(configured_runtime(safety_mode)),
        "enrich_client_context": enrich_client_tool(crm),
        "classify_request": classify_tool(classifier or default_classifier()),
        "create_ticket": ticket_tools.create_ticket,
        "route_ticket": ticket_tools.route_ticket,
        "escalate_to_human": ticket_tools.escalate_to_human,
        "send_reply": send_reply_tool(reply_sender),
        "resolve_ticket": ticket_tools.resolve_ticket,
    }
    if retrieval is not None:
        tools["search_knowledge_base"] = search_tool(
            retrieval, include_vector=answerability is not None
        )
    registry = ToolRegistry(tools)
    tickets.initialize()

    nodes = {
        Stage.INTAKE: IntakeNode(
            history, registry.toolbox(IntakeNode.name, IntakeNode.allowed_tools)
        ),
        Stage.CRM: CrmNode(registry.toolbox(CrmNode.name, CrmNode.allowed_tools)),
        Stage.SAFETY: SafetyNode(registry.toolbox(SafetyNode.name, SafetyNode.allowed_tools)),
        Stage.CLASSIFICATION: ClassificationNode(
            registry.toolbox(ClassificationNode.name, ClassificationNode.allowed_tools),
            resolve_clarification=answerability is not None,
        ),
        Stage.AUTO: AutoNode(registry.toolbox(AutoNode.name, AutoNode.allowed_tools), llm_jobs),
        Stage.L2: L2Node(
            registry.toolbox(L2Node.name, L2Node.allowed_tools),
            l2_draft_generator,
            llm_jobs,
        ),
        Stage.ESCALATED: EscalatedNode(
            registry.toolbox(EscalatedNode.name, EscalatedNode.allowed_tools)
        ),
    }
    edges = EDGES.copy()
    if retrieval is not None:
        retrieval_node = RetrievalNode(
            registry.toolbox(RetrievalNode.name, RetrievalNode.allowed_tools),
            retrieval_version,
            reranker,
            answerability,
            corpus=getattr(retrieval, "chunks", None),
            model_revision=str(getattr(getattr(retrieval, "encoder", None), "identity", "")),
            multi_source=llm_jobs is not None,
        )
        nodes[Stage.RETRIEVAL] = retrieval_node
        nodes[Stage.MULTI_INTENT] = MultiIntentNode(
            registry.toolbox(MultiIntentNode.name, MultiIntentNode.allowed_tools),
            retrieval_node,
            selected_splitter,
            auto_enabled=auto_enabled,
        )
        edges[Stage.RETRIEVAL] = edges[Stage.CLASSIFICATION]
        edges[Stage.CLASSIFICATION] = frozenset(
            {Stage.RETRIEVAL, Stage.MULTI_INTENT, Stage.ESCALATED}
        )
        edges[Stage.MULTI_INTENT] = frozenset({Stage.AUTO, Stage.L2, Stage.ESCALATED})
    if reranker is not None:
        nodes[Stage.CLARIFY] = ClarifyNode()
        edges[Stage.CLARIFY] = frozenset()
        edges[Stage.RETRIEVAL] |= {Stage.CLARIFY}
        if Stage.MULTI_INTENT in edges:
            edges[Stage.MULTI_INTENT] |= {Stage.CLARIFY}
    return Graph(
        auto_enabled=auto_enabled,
        nodes=nodes,
        edges=edges,
        resolve=partial(
            resolve,
            retrieval_enabled=retrieval is not None,
            auto_enabled=auto_enabled,
            clarify_enabled=reranker is not None,
            splitter=selected_splitter,
            generation_enabled=llm_jobs is not None,
        ),
    )
