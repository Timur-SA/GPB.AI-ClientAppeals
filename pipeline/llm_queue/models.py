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
    ensure_chat_model,
    is_decisions_model,
)

logger = logging.getLogger(__name__)


def decision_api_for_model(model: str) -> str:
    """Выбирает протокол decision-модели: Decisions API или обычный chat completions."""
    configured = os.environ.get("DECISION_MODEL_API", "").strip().casefold()
    if configured in {"", "auto"}:
        return "decisions" if is_decisions_model(model) else "chat"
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
        summary_role = (
            "SUMMARY_MODEL" if os.environ.get("SUMMARY_MODEL", "").strip() else "OPENROUTER_MODEL"
        )
        ensure_chat_model(summary_role, base.model)
        raw_generation = os.environ.get("GENERATION_MODELS", "").strip()
        generation_role = "GENERATION_MODELS" if raw_generation else summary_role
        if not raw_generation:
            raw_generation = base.model
        models = [item.strip() for item in raw_generation.split(",") if item.strip()]
        if not models:
            raise ValueError("GENERATION_MODELS не задаёт ни одной модели")
        for model in models:
            ensure_chat_model(generation_role, model)
        decision_model = os.environ.get("DECISION_MODEL", "").strip()
        if not decision_model:
            logger.warning("DECISION_MODEL не задана; используется SUMMARY_MODEL=%s", base.model)
            decision_model = base.model
        decision_config = config_with_model(base, decision_model)
        decision_api = decision_api_for_model(decision_model)
        if decision_api == "decisions":
            if base.model.casefold() == decision_model.casefold():
                raise ValueError(
                    f"DECISION_MODEL={decision_model} работает через Decisions API и не может "
                    "использоваться как SUMMARY_MODEL; укажите обычную chat-модель"
                )
            if any(model.casefold() == decision_model.casefold() for model in models):
                raise ValueError(
                    f"DECISION_MODEL={decision_model} работает через Decisions API и не может "
                    "использоваться в GENERATION_MODELS; укажите другую модель"
                )
        decision: OpenRouterDraftGenerator | OpenRouterDecisionsGenerator
        if decision_api == "decisions":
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
