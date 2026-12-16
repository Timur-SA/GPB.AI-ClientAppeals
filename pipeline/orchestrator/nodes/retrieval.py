from typing import cast

from pipeline.DataModels import AgentState
from pipeline.orchestrator.tools import SearchResponse, ToolBox
from pydantic import JsonValue

# В GPB-45 отдельные документы уточняют продукт внутри категории классификатора.
PRODUCT_GROUPS = {
    "cards": frozenset({"cards", "credit_cards", "debit_cards"}),
    "deposits": frozenset({"deposits", "savings_accounts"}),
}


def _products(state: AgentState) -> frozenset[str]:
    assert state.classification is not None
    category = state.classification.category
    return PRODUCT_GROUPS.get(category, frozenset({category}))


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
        result = cast(
            SearchResponse,
            self.tools.invoke(
                "search_knowledge_base",
                {"text": state.text_model, "products": _products(state), "version": self.version},
            ),
        )
        return state.model_copy(update={"retrieved_chunks": result.hits})

    def describe(self, state: AgentState) -> dict[str, JsonValue]:
        return {
            "products": [*sorted(_products(state))],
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
