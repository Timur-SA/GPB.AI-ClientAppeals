"""Выбор моделей OpenRouter для генерации, проверки и суммаризации ответов."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass

from pipeline.l2.openrouter import (
    OpenRouterConfig,
    OpenRouterDraftGenerator,
    config_with_model,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ModelSettings:
    generation: tuple[OpenRouterDraftGenerator, ...]
    decision: OpenRouterDraftGenerator
    summary: OpenRouterDraftGenerator

    @property
    def primary_generation(self) -> OpenRouterDraftGenerator:
        return self.generation[0]

    @classmethod
    def from_env(cls) -> ModelSettings:
        base = OpenRouterConfig.from_env(model_var="SUMMARY_MODEL")
        raw_generation = os.environ.get("GENERATION_MODELS", "").strip()
        if not raw_generation:
            raw_generation = base.model
        models = [item.strip() for item in raw_generation.split(",") if item.strip()]
        if not models:
            raise ValueError("GENERATION_MODELS не задаёт ни одной модели")
        decision_model = os.environ.get("DECISION_MODEL", "").strip()
        if not decision_model:
            logger.warning("DECISION_MODEL не задана; используется SUMMARY_MODEL=%s", base.model)
            decision_model = base.model
        return cls(
            generation=tuple(
                OpenRouterDraftGenerator(config_with_model(base, model)) for model in models
            ),
            decision=OpenRouterDraftGenerator(config_with_model(base, decision_model)),
            summary=OpenRouterDraftGenerator(base),
        )
