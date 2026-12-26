from __future__ import annotations

from collections.abc import Generator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from time import perf_counter
from typing import TYPE_CHECKING, Any

from pipeline.agent_intake import safety
from pipeline.agent_intake.tools import Tool
from pipeline.DataModels import AttachmentMeta, Classification, CRMClientContext, EscalationReason
from pipeline.orchestrator.classification import Classifier
from pipeline.retrieval.chunks import SearchResult
from pydantic import BaseModel, ConfigDict, Field, JsonValue

if TYPE_CHECKING:
    from pipeline.agent_intake.ml_safety import SafetyRuntime
    from pipeline.retrieval.index import HybridSearch

FORBIDDEN_TOOLS = frozenset(
    {
        "execute_transfer",
        "move_money",
        "send_money",
        "block_card",
        "unblock_card",
        "change_limit",
        "change_tariff",
        "close_product",
        "close_account",
        "issue_loan",
        "update_personal_data",
        "confirm_operation",
        "kyc_check",
        "kyc_verify",
        "give_financial_advice",
        "give_legal_advice",
    }
)


class ToolPolicyError(RuntimeError):
    pass


class ForbiddenToolError(ToolPolicyError):
    pass


class UnknownToolError(ToolPolicyError):
    pass


class DetectSafetyArguments(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str = Field(repr=False)
    attachments_meta: list[AttachmentMeta] = Field(default_factory=list)
    attachment_texts: list[str] = Field(default_factory=list, repr=False)
    has_sensitive_data: bool = False


class DetectSafetyResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    reasons: list[EscalationReason] = Field(default_factory=list)


def detect_safety(arguments: DetectSafetyArguments) -> Mapping[str, object]:
    reasons = safety.get_text_safety_reasons(
        arguments.text,
        arguments.attachments_meta,
        arguments.attachment_texts,
        has_sensitive_data=arguments.has_sensitive_data,
    )
    return {"reasons": [EscalationReason(reason) for reason in reasons]}


def safety_tool(runtime: SafetyRuntime | None) -> Tool[DetectSafetyArguments, DetectSafetyResult]:
    def handler(arguments: DetectSafetyArguments) -> Mapping[str, object]:
        texts = safety.attachment_texts_for(arguments.attachments_meta)
        reasons = safety.get_text_safety_reasons(
            arguments.text,
            arguments.attachments_meta,
            texts,
            has_sensitive_data=arguments.has_sensitive_data,
            extended_quotes=True,
        )
        if not reasons and runtime is not None:
            reasons.extend(
                reason.value
                for reason in runtime.detect(
                    [arguments.text, *texts], has_attachments=bool(arguments.attachments_meta)
                )
            )
        return {"reasons": [EscalationReason(reason) for reason in reasons]}

    return Tool(DetectSafetyArguments, DetectSafetyResult, handler)


DETECT_SAFETY_ISSUES = Tool(DetectSafetyArguments, DetectSafetyResult, detect_safety)


class EnrichClientArguments(BaseModel):
    model_config = ConfigDict(extra="forbid")

    client_id: str


class EnrichClientResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    context: CRMClientContext
    degraded: bool


def enrich_client_tool(crm: Any) -> Tool[EnrichClientArguments, EnrichClientResult]:
    def handler(arguments: EnrichClientArguments) -> Mapping[str, object]:
        context, degraded = crm.get_context(arguments.client_id)
        return {"context": context, "degraded": degraded}

    return Tool(EnrichClientArguments, EnrichClientResult, handler)


class ClassifyArguments(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str = Field(repr=False)
    context: CRMClientContext | None = None


class ClassifyResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    classification: Classification


def classify_tool(classifier: Classifier) -> Tool[ClassifyArguments, ClassifyResult]:
    def handler(arguments: ClassifyArguments) -> Mapping[str, object]:
        classification = classifier.classify(arguments.text, arguments.context)
        return {"classification": classification}

    return Tool(ClassifyArguments, ClassifyResult, handler)


class SearchArguments(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str = Field(repr=False)
    products: frozenset[str] | None = None
    version: str
    chunk_ids: frozenset[str] | None = None


class SearchResponse(BaseModel):
    hits: list[SearchResult]
    query_vector: list[float] | None = Field(default=None, repr=False)
    encoder_identity: str | None = None


def search_tool(
    engine: HybridSearch, *, include_vector: bool = False
) -> Tool[SearchArguments, SearchResponse]:
    def handler(arguments: SearchArguments) -> Mapping[str, object]:
        if not include_vector:
            return {
                "hits": engine.search(
                    arguments.text,
                    product=arguments.products,
                    version=arguments.version,
                    chunk_ids=arguments.chunk_ids,
                )
            }
        hits, vector = engine.search_with_vector(
            arguments.text,
            product=arguments.products,
            version=arguments.version,
            chunk_ids=arguments.chunk_ids,
        )
        return {
            "hits": hits,
            "query_vector": vector.tolist() if vector is not None else None,
            "encoder_identity": engine.encoder.identity,
        }

    return Tool(SearchArguments, SearchResponse, handler)


_calls: ContextVar[list[JsonValue] | None] = ContextVar("tool_calls", default=None)


@contextmanager
def capture_tool_calls() -> Generator[list[JsonValue]]:
    events: list[JsonValue] = []
    token = _calls.set(events)
    try:
        yield events
    finally:
        _calls.reset(token)


class ToolBox:
    def __init__(
        self, owner: str, allowed: frozenset[str], tools: Mapping[str, Tool[Any, Any]]
    ) -> None:
        self.owner = owner
        self.allowed = allowed
        self._tools = tools

    def invoke(self, name: str, arguments: Mapping[str, object]) -> BaseModel:
        if name not in self.allowed:
            raise ForbiddenToolError(f"{self.owner} is not allowed to call {name}")
        start = perf_counter()
        status = "error"
        try:
            result = self._tools[name].invoke(arguments)
            status = "ok"
            return result
        finally:
            calls = _calls.get()
            if calls is not None:
                calls.append(
                    {
                        "name": name,
                        "status": status,
                        "duration_ms": round((perf_counter() - start) * 1000, 3),
                    }
                )


class ToolRegistry:
    def __init__(self, tools: Mapping[str, Tool[Any, Any]]) -> None:
        forbidden = FORBIDDEN_TOOLS & set(tools)
        if forbidden:
            raise ForbiddenToolError(f"registry contains forbidden tools: {sorted(forbidden)}")
        self._tools = dict(tools)

    @property
    def names(self) -> frozenset[str]:
        return frozenset(self._tools)

    def toolbox(self, owner: str, allowed: frozenset[str]) -> ToolBox:
        unknown = allowed - self.names
        if unknown:
            raise UnknownToolError(f"{owner} references unknown tools: {sorted(unknown)}")
        return ToolBox(owner, allowed, self._tools)
