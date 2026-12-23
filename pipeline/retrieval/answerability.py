"""Calibrated document admission using BGE-M3 and the MiniLM relevance logit."""

import json
from math import exp, fsum, isfinite
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

from .chunks import CORPUS_DIR
from .reranker import EnglishRussianMiniLMReranker

if TYPE_CHECKING:
    from .dense import Encoder

DEFAULT_HEAD = CORPUS_DIR.resolve() / "gpb58/answerability-head.json"


class Answerability(Protocol):
    threshold: float

    def score(
        self,
        question: str,
        reranker_score: float,
        query_vector: list[float] | None,
        encoder_identity: str | None,
    ) -> float: ...


class BGEAnswerability:
    def __init__(self, encoder: Encoder, path: Path = DEFAULT_HEAD) -> None:
        with path.open(encoding="utf-8") as source:
            head = json.load(source)
        self.encoder = encoder
        self.threshold = float(head["threshold"])
        self.coefficients = tuple(float(value) for value in head["coefficients"])
        self.intercept = float(head["intercept"])
        self.score_scale = float(head["score_scale"])
        expected_reranker = (
            f"{EnglishRussianMiniLMReranker.model_id}@{EnglishRussianMiniLMReranker.revision}"
        )
        if (
            head["format_version"] != 1
            or head["encoder"] != encoder.identity
            or head["reranker"] != expected_reranker
            or len(self.coefficients) != encoder.dimension + 1
            or not 0 < self.threshold < 1
            or not self.score_scale > 0
            or not all(
                isfinite(value) for value in (*self.coefficients, self.intercept, self.score_scale)
            )
        ):
            raise ValueError("Несовместимый артефакт проверки опоры")

    def score(
        self,
        question: str,
        reranker_score: float,
        query_vector: list[float] | None,
        encoder_identity: str | None,
    ) -> float:
        # BGE search already produced the same embedding; avoid a second inference.
        vector = query_vector if encoder_identity == self.encoder.identity else None
        if vector is None:
            vector = self.encoder.query(question).tolist()
        if (
            len(vector) != self.encoder.dimension
            or not all(isfinite(value) for value in vector)
            or not isfinite(reranker_score)
        ):
            raise ValueError("Некорректные признаки проверки опоры")
        features = [*vector, reranker_score / self.score_scale]
        logit = self.intercept + fsum(
            weight * value for weight, value in zip(self.coefficients, features, strict=True)
        )
        if logit >= 0:
            return 1.0 / (1.0 + exp(-logit))
        value = exp(logit)
        return value / (1.0 + value)


def create_answerability(search_encoder: Encoder) -> BGEAnswerability:
    from .bge import BGEEncoder

    encoder = search_encoder if search_encoder.identity == BGEEncoder.identity else BGEEncoder()
    return BGEAnswerability(encoder)
