"""Локальное кодирование запросов и документов моделями E5 и USER2."""

from itertools import batched
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

type Vectors = NDArray[np.float32]


class Encoder(Protocol):
    identity: str
    dimension: int

    def passages(self, texts: list[str]) -> Vectors: ...

    def query(self, text: str) -> Vectors: ...


class E5Encoder:
    model_id = "intfloat/multilingual-e5-small"
    revision = "614241f622f53c4eeff9890bdc4f31cfecc418b3"
    identity = f"{model_id}@{revision}"
    dimension = 384

    def __init__(self) -> None:
        from transformers import AutoModel, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(self.model_id, revision=self.revision)
        if tokenizer is None:
            raise ValueError(f"Не удалось загрузить токенизатор {self.model_id}")
        self.tokenizer = tokenizer
        self.model = AutoModel.from_pretrained(
            self.model_id, revision=self.revision, use_safetensors=True
        ).eval()

    def _encode(self, texts: list[str], *, truncate: bool = False) -> Vectors:
        import torch

        tokens = self.tokenizer(
            texts,
            padding=True,
            truncation=truncate,
            max_length=512 if truncate else None,
            return_tensors="pt",
        )
        if tokens["input_ids"].shape[1] > 512:
            raise ValueError("Чанк превышает лимит E5 в 512 токенов. Разделите его.")
        with torch.inference_mode():
            hidden = self.model(**tokens).last_hidden_state
            mask = tokens["attention_mask"].unsqueeze(-1)
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1)
            return torch.nn.functional.normalize(pooled, dim=1).cpu().numpy()

    def passages(self, texts: list[str]) -> Vectors:
        batches = [
            self._encode([f"passage: {text}" for text in batch])
            for batch in batched(texts, 8, strict=False)
        ]
        return np.concatenate(batches)

    def query(self, text: str) -> Vectors:
        # BM25 видит весь вопрос. Длинное обращение не должно прерывать работу графа.
        return self._encode([f"query: {text}"], truncate=True)[0]


class User2Encoder(E5Encoder):
    """Лёгкий энкодер USER2-small для ограниченной по памяти машины."""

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


# Историческое имя из экспериментов: оставляем псевдоним для скриптов и замеров.
User2SmallEncoder = User2Encoder
