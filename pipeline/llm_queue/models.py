"""Выбор моделей OpenRouter для генерации, проверки и суммаризации ответов."""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from urllib.request import Request, build_opener

from pipeline.l2.openrouter import (
    OpenRouterConfig,
    OpenRouterDecisionsGenerator,
    OpenRouterDraftGenerator,
    config_with_model,
)

logger = logging.getLogger(__name__)


def decision_api_for_model(model: str) -> str:
    """Выбирает протокол decision-модели: Decisions API или обычный chat completions."""
    configured = os.environ.get("DECISION_MODEL_API", "").strip().casefold()
    if configured in {"", "auto"}:
        return "decisions" if model.casefold().endswith("-decisions") else "chat"
    if configured not in {"chat", "decisions"}:
        raise ValueError("DECISION_MODEL_API должен быть auto, chat или decisions")
    return configured


@dataclass(frozen=True)
class ModelSettings:
    generation: tuple[OpenRouterDraftGenerator, ...]
    decision: OpenRouterDraftGenerator | OpenRouterDecisionsGenerator
    summary: OpenRouterDraftGenerator

    @property
    def primary_generation(self) -> OpenRouterDraftGenerator:
        return self.generation[0]

    @property
    def uses_decisions_api(self) -> bool:
        return isinstance(self.decision, OpenRouterDecisionsGenerator)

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
        decision_config = config_with_model(base, decision_model)
        decision: OpenRouterDraftGenerator | OpenRouterDecisionsGenerator
        if decision_api_for_model(decision_model) == "decisions":
            decision = OpenRouterDecisionsGenerator(decision_config)
        else:
            decision = OpenRouterDraftGenerator(decision_config)
        return cls(
            generation=tuple(
                OpenRouterDraftGenerator(config_with_model(base, model)) for model in models
            ),
            decision=decision,
            summary=OpenRouterDraftGenerator(base),
        )

    def warn_if_decision_is_unusual(self) -> None:
        """Проверяет модель в подходящем каталоге и предупреждает, но не блокирует запуск."""
        config = self.decision.config
        decisions_api = self.uses_decisions_api
        catalog_url = (
            f"{config.base_url}/models?output_modalities=decisions"
            if decisions_api
            else f"{config.base_url}/models"
        )
        protocol = "Decisions API" if decisions_api else "chat completions"
        try:
            request = Request(
                catalog_url,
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
                    "DECISION_MODEL=%s не найден в каталоге %s; продолжаю через %s",
                    config.model,
                    protocol,
                    protocol,
                )
                return
            supported = entry.get("supported_parameters")
            if (
                not decisions_api
                and isinstance(supported, list)
                and "response_format" not in supported
            ):
                logger.warning(
                    "DECISION_MODEL=%s не заявлена как JSON-capable; продолжаю со строгим JSON",
                    config.model,
                )
        except Exception as error:
            logger.warning(
                "Не удалось проверить DECISION_MODEL=%s в каталоге %s (%s); продолжаю через %s",
                config.model,
                protocol,
                type(error).__name__,
                protocol,
            )
