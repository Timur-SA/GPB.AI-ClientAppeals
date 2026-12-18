from typing import cast

from pipeline.DataModels import AgentState, Complexity
from pipeline.l2.briefing import regulation_filters
from pipeline.l2.entities import redact_residual_numbers
from pipeline.orchestrator.tools import SearchResponse, ToolBox
from pydantic import JsonValue

# В GPB-45 отдельные документы уточняют продукт внутри категории классификатора.
PRODUCT_GROUPS = {
    "cards": frozenset({"cards", "credit_cards", "debit_cards"}),
    "deposits": frozenset({"deposits", "savings_accounts"}),
}


def _filters(state: AgentState, version: str) -> tuple[frozenset[str], frozenset[str] | None]:
    assert state.classification is not None
    if state.classification.complexity is Complexity.COMPLEX:
        products, chunks = regulation_filters(state.text_l2 or state.text_model, version)
        if chunks:
            return products, chunks
    category = state.classification.category
    return PRODUCT_GROUPS.get(category, frozenset({category})), None


class RetrievalNode:
    name = "retrieval"
    requires = frozenset({"classification", "text_model"})
    writes = frozenset({"retrieved_chunks"})
    allowed_tools = frozenset({"search_knowledge_base"})
    is_stub = False

    def __init__(self, tools: ToolBox, version: str) -> None:
        self.tools = tools
        self.version = version.strip()
        if not self.version:
            raise ValueError("Укажите версию документов для поиска")

    def __call__(self, state: AgentState) -> AgentState:
        products, chunks = _filters(state, self.version)
        result = cast(
            SearchResponse,
            self.tools.invoke(
                "search_knowledge_base",
                {
                    "text": redact_residual_numbers(state.text_model),
                    "products": products,
                    "chunk_ids": chunks,
                    "version": self.version,
                },
            ),
        )
        return state.model_copy(update={"retrieved_chunks": result.hits})

    def describe(self, state: AgentState) -> dict[str, JsonValue]:
        products, chunks = _filters(state, self.version)
        return {
            "products": [*sorted(products)],
            "chunk_ids": [*sorted(chunks)] if chunks is not None else None,
            "version": self.version,
            "sources": [
                {
                    "chunk_id": hit.chunk.chunk_id,
                    "section": hit.chunk.section,
                    "source_url": str(hit.chunk.source_url),
                    "product": hit.chunk.product,
                    "version": hit.chunk.version,
                    "score": hit.score,
                    "bm25_score": hit.bm25_score,
                    "dense_score": hit.dense_score,
                }
                for hit in state.retrieved_chunks
            ],
        }
