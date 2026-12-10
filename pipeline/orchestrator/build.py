from typing import Any

from pipeline.agent_intake.history import SQLiteHistory
from pipeline.agent_intake.tickets import TicketRepository, TicketTools
from pipeline.agent_intake.tools import PREPARE_TEXT
from pipeline.classification.factory import default_classifier
from pipeline.DataModels import Stage
from pipeline.orchestrator.classification import Classifier
from pipeline.orchestrator.engine import Graph
from pipeline.orchestrator.nodes import (
    AutoNode,
    ClassificationNode,
    CrmNode,
    EscalatedNode,
    IntakeNode,
    L2Node,
    SafetyNode,
)
from pipeline.orchestrator.policy import resolve
from pipeline.orchestrator.tools import (
    DETECT_SAFETY_ISSUES,
    ToolRegistry,
    classify_tool,
    enrich_client_tool,
)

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
) -> Graph:
    ticket_tools = TicketTools(tickets)
    registry = ToolRegistry(
        {
            "prepare_text": PREPARE_TEXT,
            "detect_safety_issues": DETECT_SAFETY_ISSUES,
            "enrich_client_context": enrich_client_tool(crm),
            "classify_request": classify_tool(classifier or default_classifier()),
            "create_ticket": ticket_tools.create_ticket,
            "route_ticket": ticket_tools.route_ticket,
            "escalate_to_human": ticket_tools.escalate_to_human,
        }
    )
    tickets.initialize()

    nodes = {
        Stage.INTAKE: IntakeNode(
            history, registry.toolbox(IntakeNode.name, IntakeNode.allowed_tools)
        ),
        Stage.CRM: CrmNode(registry.toolbox(CrmNode.name, CrmNode.allowed_tools)),
        Stage.SAFETY: SafetyNode(
            registry.toolbox(SafetyNode.name, SafetyNode.allowed_tools)
        ),
        Stage.CLASSIFICATION: ClassificationNode(
            registry.toolbox(ClassificationNode.name, ClassificationNode.allowed_tools)
        ),
        Stage.AUTO: AutoNode(registry.toolbox(AutoNode.name, AutoNode.allowed_tools)),
        Stage.L2: L2Node(registry.toolbox(L2Node.name, L2Node.allowed_tools)),
        Stage.ESCALATED: EscalatedNode(
            registry.toolbox(EscalatedNode.name, EscalatedNode.allowed_tools)
        ),
    }
    return Graph(nodes=nodes, edges=EDGES, resolve=resolve)
