"""Pinned local cross-encoders for ranking question and document pairs."""

from typing import Protocol


class Reranker(Protocol):
    def score(self, query: str, passages: list[str]) -> list[float]: ...


class BGEReranker:
    model_id = "BAAI/bge-reranker-v2-m3"
    revision = "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e"

    def __init__(self) -> None:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        tokenizer = AutoTokenizer.from_pretrained(self.model_id, revision=self.revision)
        if tokenizer is None:
            raise ValueError(f"Не удалось загрузить токенизатор {self.model_id}")
        self.tokenizer = tokenizer
        self.model = AutoModelForSequenceClassification.from_pretrained(
            self.model_id, revision=self.revision, use_safetensors=True, dtype=torch.float32
        ).eval()

    def score(self, query: str, passages: list[str]) -> list[float]:
        tokens = self.tokenizer(
            [query] * len(passages),
            passages,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        )
        with self.torch.inference_mode():
            return self.model(**tokens).logits.flatten().tolist()


class EnglishRussianMiniLMReranker(BGEReranker):
    model_id = "qilowoq/mmarco-mMiniLMv2-L12-H384-v1-en-ru"
    revision = "9f6f0f0d2a812ebc93954f30e980b81495bd9ab1"
