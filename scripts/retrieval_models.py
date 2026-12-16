"""Локальные модели для экспериментов с поиском."""

from itertools import batched

import numpy as np
import torch
from pipeline.retrieval.bge import BGEEncoder
from pipeline.retrieval.dense import E5Encoder, Vectors
from transformers import AutoModelForSequenceClassification, AutoTokenizer


class UserBGEEncoder(BGEEncoder):
    model_id = "deepvk/USER-bge-m3"
    revision = "0cc6cfe48e260fb0474c753087a69369e88709ae"
    identity = f"{model_id}@{revision}"
    safetensors = True


class User2SmallEncoder(E5Encoder):
    model_id = "deepvk/USER2-small"
    revision = "23f65b34cf7632032061f5cc66c14714e6d4cee4"
    identity = f"{model_id}@{revision}"

    def passages(self, texts: list[str]) -> Vectors:
        return np.concatenate(
            [
                self._encode([f"search_document: {text}" for text in batch])
                for batch in batched(texts, 8, strict=False)
            ]
        )

    def query(self, text: str) -> Vectors:
        return self._encode([f"search_query: {text}"], truncate=True)[0]


class QwenEncoder(BGEEncoder):
    model_id = "Qwen/Qwen3-Embedding-0.6B"
    revision = "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"
    identity = f"{model_id}@{revision}"
    safetensors = True

    def __init__(self) -> None:
        super().__init__()
        self.tokenizer.padding_side = "left"
        self.model.config.use_cache = False

    def _encode(self, texts: list[str], *, truncate: bool = False) -> Vectors:
        tokens = self.tokenizer(
            texts,
            padding=True,
            truncation=truncate,
            max_length=512 if truncate else None,
            return_tensors="pt",
        )
        with torch.inference_mode():
            hidden = self.model(**tokens).last_hidden_state[:, -1]
            return torch.nn.functional.normalize(hidden.float()).numpy()

    def query(self, text: str) -> Vectors:
        task = (
            "Given a banking support question, retrieve relevant passages that answer the question"
        )
        return super().query(f"Instruct: {task}\nQuery:{text}")


class BGEReranker:
    model_id = "BAAI/bge-reranker-v2-m3"
    revision = "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e"

    def __init__(self) -> None:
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
        with torch.inference_mode():
            return self.model(**tokens).logits.flatten().tolist()
