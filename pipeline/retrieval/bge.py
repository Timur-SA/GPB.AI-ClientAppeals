"""Локальные смысловые векторы BGE-M3."""

from itertools import batched

import numpy as np

from .dense import Vectors


class BGEEncoder:
    model_id = "BAAI/bge-m3"
    revision = "5617a9f61b028005a4858fdac845db406aefb181"
    identity = f"{model_id}@{revision}"
    dimension = 1024
    safetensors = False

    def __init__(self) -> None:
        import torch
        from transformers import AutoModel, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(self.model_id, revision=self.revision)
        if tokenizer is None:
            raise ValueError(f"Не удалось загрузить токенизатор {self.model_id}")
        self.tokenizer = tokenizer
        self.model = AutoModel.from_pretrained(
            self.model_id,
            revision=self.revision,
            use_safetensors=self.safetensors,
            weights_only=True,
            dtype=torch.float32,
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
        with torch.inference_mode():
            return torch.nn.functional.normalize(
                self.model(**tokens).last_hidden_state[:, 0]
            ).numpy()

    def passages(self, texts: list[str]) -> Vectors:
        return np.concatenate(
            [self._encode(list(batch)) for batch in batched(texts, 8, strict=False)]
        )

    def query(self, text: str) -> Vectors:
        return self._encode([text], truncate=True)[0]
