from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from time import perf_counter
from typing import Protocol

from pipeline.agent_intake.history import ThreadNotFound
from pipeline.agent_intake.sessions import RequestConflict
from pipeline.DataModels import (
    AgentState,
    EscalationReason,
    ResolutionType,
    Stage,
    TraceEvent,
    TraceStatus,
)
from pipeline.orchestrator.costs import ExternalUsage, capture_external_costs, external_cost_details
from pipeline.orchestrator.diagnostics import faq_diagnostic
from pipeline.orchestrator.tools import capture_tool_calls
from pydantic import JsonValue


class GraphError(RuntimeError):
    pass


class ContractViolation(GraphError):
    pass


class MissingRequirement(GraphError):
    pass


class InvalidTransition(GraphError):
    pass


class GraphExecutionError(GraphError):
    pass


class Node(Protocol):
    name: str
    requires: frozenset[str]
    writes: frozenset[str]
    allowed_tools: frozenset[str]

    @property
    def is_stub(self) -> bool | Callable[[AgentState], bool]: ...

    def __call__(self, state: AgentState) -> AgentState: ...


def _utc_now() -> datetime:
    return datetime.now(UTC)


@dataclass(frozen=True)
class Graph:
    nodes: Mapping[Stage, Node]
    edges: Mapping[Stage, frozenset[Stage]]
    resolve: Callable[[AgentState], Stage]
    start: Stage = Stage.INTAKE
    clock: Callable[[], datetime] = _utc_now
    auto_enabled: bool = True

    def __post_init__(self) -> None:
        self._validate()

    def run(
        self,
        state: AgentState,
        *,
        resume: bool = False,
        save_checkpoint: Callable[[AgentState, Stage | None], None] | None = None,
    ) -> AgentState:
        current = state if resume else state.model_copy(update={"stage": self.start, "trace": []})
        while True:
            node = self.nodes[current.stage]
            self._check_requirements(node, current)
            before = current.model_dump()
            started_at = self.clock()
            started = perf_counter()

            try:
                with capture_tool_calls() as calls, capture_external_costs() as costs:
                    updated = node(current)
            except RequestConflict, ThreadNotFound:
                raise
            except Exception as error:
                current = self._recover(
                    current, started_at, (perf_counter() - started) * 1000, error, calls, costs
                )
                if save_checkpoint is not None:
                    save_checkpoint(current, current.stage)
                continue

            duration_ms = (perf_counter() - started) * 1000
            if not isinstance(updated, AgentState):
                raise ContractViolation(f"{node.name} returned {type(updated).__name__}")
            if updated.stage is not current.stage:
                raise ContractViolation(f"{node.name} changed its own stage")
            changed = self._changed_fields(before, updated.model_dump())
            unexpected = changed - node.writes - {"stage"}
            if unexpected:
                raise ContractViolation(
                    f"{node.name} wrote undeclared fields: {sorted(unexpected)}"
                )

            outgoing = self.edges[current.stage]
            details: dict[str, JsonValue] = {
                "changed": [*sorted(changed)],
                "decision": updated.decision,
                "reasons": [*updated.reasons],
                "tool_calls": calls,
            }
            describe = getattr(node, "describe", None)
            if describe is not None:
                details.update(describe(updated))
            details.update(external_cost_details(costs))
            if not outgoing:
                details["faq_diagnostic"] = faq_diagnostic(updated, auto_enabled=self.auto_enabled)
            is_stub = self._is_stub(node, updated)
            event = TraceEvent(
                node=current.stage,
                status=TraceStatus.OK,
                started_at=started_at,
                duration_ms=round(duration_ms, 3),
                is_stub=is_stub,
                details=details,
            )
            if not outgoing:
                final = updated.model_copy(update={"trace": [*updated.trace, event]})
                if save_checkpoint is not None:
                    save_checkpoint(final, None)
                return final

            next_stage = self.resolve(updated)
            if next_stage not in outgoing:
                raise InvalidTransition(f"{current.stage} -> {next_stage}")
            current = updated.model_copy(
                update={
                    "stage": next_stage,
                    "trace": [*updated.trace, event.model_copy(update={"edge": next_stage})],
                }
            )

            if save_checkpoint is not None:
                save_checkpoint(current, next_stage)

    def _recover(
        self,
        state: AgentState,
        started_at: datetime,
        duration_ms: float,
        error: Exception,
        calls: list[JsonValue],
        costs: list[ExternalUsage],
    ) -> AgentState:
        if state.stage in {Stage.INTAKE, Stage.ESCALATED}:
            raise GraphExecutionError("intake or escalation node failed") from error
        event = TraceEvent(
            node=state.stage,
            status=TraceStatus.ERROR,
            edge=Stage.ESCALATED,
            started_at=started_at,
            duration_ms=round(duration_ms, 3),
            is_stub=self._is_stub(self.nodes[state.stage], state),
            details={
                "error": type(error).__name__,
                "tool_calls": calls,
                **external_cost_details(costs),
            },
        )
        updates: dict[str, object] = {
            "stage": Stage.ESCALATED,
            "decision": ResolutionType.ESCALATED.value,
            "reasons": [EscalationReason.SYSTEM_FALLBACK.value],
            "trace": [*state.trace, event],
        }
        if state.intents:
            updates["intents"] = [
                intent.model_copy(
                    update={
                        "decision": ResolutionType.ESCALATED.value,
                        "reasons": [EscalationReason.SYSTEM_FALLBACK.value],
                        "answer": None,
                        "evidence_excerpt": None,
                        "grounding": None,
                    }
                )
                for intent in state.intents
            ]
            updates["answer"] = None
            updates["reply_verified"] = False
            updates["reply_sent"] = False
        return state.model_copy(update=updates)

    @staticmethod
    def _is_stub(node: Node, state: AgentState) -> bool:
        value = getattr(node, "is_stub", False)
        return bool(value(state)) if callable(value) else bool(value)

    @staticmethod
    def _check_requirements(node: Node, state: AgentState) -> None:
        missing = sorted(name for name in node.requires if getattr(state, name, None) is None)
        if missing:
            raise MissingRequirement(f"{node.name} requires {missing}")

    @staticmethod
    def _changed_fields(before: dict, after: dict) -> set[str]:
        return {key for key in before.keys() | after.keys() if before.get(key) != after.get(key)}

    def _validate(self) -> None:
        if self.start not in self.nodes:
            raise GraphError(f"start stage {self.start} has no node")
        missing_edges = set(self.nodes) - set(self.edges)
        if missing_edges:
            raise GraphError(f"edges are not declared for {sorted(missing_edges)}")
        for stage, targets in self.edges.items():
            unknown = targets - set(self.nodes)
            if unknown:
                raise GraphError(f"{stage} points to unknown stages {sorted(unknown)}")
        for stage, node in self.nodes.items():
            if node.name != stage.value:
                raise GraphError(f"node {node.name} is registered as {stage}")

        reachable = {self.start}
        queue = [self.start]
        while queue:
            for target in self.edges[queue.pop()]:
                if target not in reachable:
                    reachable.add(target)
                    queue.append(target)
        unreachable = set(self.nodes) - reachable
        if unreachable:
            raise GraphError(f"unreachable stages {sorted(unreachable)}")
