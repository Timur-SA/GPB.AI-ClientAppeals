"""Выбор моделей OpenRouter для генерации, проверки и суммаризации ответов."""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from urllib.request import Request, build_opener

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

    def warn_if_decision_is_unusual(self) -> None:
        """Пишет предупреждение, если модель не заявлена как JSON-capable, но не падает."""
        config = self.decision.config
        try:
            request = Request(
                f"{config.base_url}/models",
                headers={
                    "Authorization": f"Bearer {config.api_key}",
                    "Accept": "application/json",
                },
            )
            with build_opener().open(request, timeout=min(config.timeout_seconds, 10)) as response:
                body = response.read(1_000_001)
            if len(body) > 1_000_000:
                raise ValueError("Response too large")
            catalog = json.loads(body)
            items = catalog.get("data") if isinstance(catalog, dict) else None
            if not isinstance(items, list):
                raise ValueError("Catalog is not a list")
            entry = next(
                (
                    item
                    for item in items
                    if isinstance(item, dict) and item.get("id") == config.model
                ),
                None,
            )
            if entry is None:
                logger.warning(
                    "DECISION_MODEL=%s не найден в каталоге; продолжаю со строгим JSON",
                    config.model,
                )
                return
            supported = entry.get("supported_parameters")
            if isinstance(supported, list) and "response_format" not in supported:
                logger.warning(
                    "DECISION_MODEL=%s не заявлена как JSON/decision-модель; "
                    "продолжаю со строгим JSON",
                    config.model,
                )
        except Exception as error:
            logger.warning(
                "Не удалось проверить DECISION_MODEL=%s в каталоге (%s); продолжаю со строгим JSON",
                config.model,
                type(error).__name__,
            )
