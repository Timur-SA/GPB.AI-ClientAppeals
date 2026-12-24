"""Локальная проверка безопасности по зафиксированной конфигурации GPB-79."""

import hashlib
import json
import math
import os
import re
from collections.abc import Iterator
from pathlib import Path
from threading import Lock
from typing import Any
from unicodedata import normalize

from pipeline.agent_intake.attribution import DIRECTED_ADDRESS, author_fragments
from pipeline.agent_intake.safety import EXTRA_REPORTED_QUOTE_PATTERN, REPORTED_QUOTE_PATTERN
from pipeline.agent_intake.status_question import status_question_context
from pipeline.agent_intake.tools import PREPARE_TEXT
from pipeline.DataModels import EscalationReason

MANIFEST_SHA256 = "4b107744bfd0b6333979bdb6a05da69983f0b9ab179441e0b47670f6e1d7a7cc"
_manifest_bytes = Path(__file__).with_name("safety_manifest.json").read_bytes()
if hashlib.sha256(_manifest_bytes).hexdigest() != MANIFEST_SHA256:
    raise ValueError("Нарушена целостность конфигурации проверки безопасности")
MANIFEST = json.loads(_manifest_bytes)
PREPROCESSING = MANIFEST["preprocessing"]
FIELD = re.compile(PREPROCESSING["structured_field"])
PUNCT = re.compile(PREPROCESSING["structured_replace"])


def verify_files(directory: Path, files: dict[str, str]) -> int:
    # Автозагрузчики могут использовать незаявленные адаптеры и настройки токенизатора.
    extras = {entry.name for entry in directory.iterdir()} - files.keys()
    if extras - {"README.md", "calibration.json"}:
        raise ValueError("Посторонние файлы модели")
    size = 0
    for filename, expected in files.items():
        path = directory / filename
        length = path.stat().st_size
        size += length
        digest = (
            hashlib.sha1(f"blob {length}\0".encode(), usedforsecurity=False)
            if len(expected) == 40
            else hashlib.sha256()
        )
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != expected:
            raise ValueError("Нарушена целостность модели")
    return size


def model_inputs(sources: list[str], *, toxic: bool) -> list[str]:
    parts = []
    for source in sources:
        masked = PREPARE_TEXT.invoke({"text": normalize("NFKC", source)}).text_model
        if source.strip() and not masked.strip():
            raise InvalidSource("Потерян источник")
        if toxic:
            parts.extend(author_fragments(masked.casefold()))
        elif masked.strip():
            parts.append(masked.strip())
    return parts


def structured(parts: list[str]) -> list[str]:
    return [
        PUNCT.sub(" ", part).strip()
        for part in parts
        if "{" in part and "}" in part and FIELD.search(part)
    ]


def lines(parts: list[str]) -> list[str]:
    return [
        line.strip()
        for part in parts
        if len(part) >= PREPROCESSING["lines_from_chars"]
        for line in part.splitlines()
        if line.strip()
    ]


class InvalidSource(ValueError):
    """Вход нельзя проверить полностью. Остальные запросы продолжают обслуживаться."""


def check_coverage(
    tokenizer: Any, parts: list[str], mapping: list[int], tokens: Any, window: int, stride: int
) -> None:
    masks = tokens.pop("special_tokens_mask").tolist()
    ids = tokens["input_ids"].tolist()
    originals = tokenizer(
        parts, add_special_tokens=False, truncation=False, padding=False, verbose=False
    )["input_ids"]
    width = window - tokenizer.num_special_tokens_to_add(pair=False)
    if len(originals) != len(parts) or width <= stride:
        raise InvalidSource("Некорректная токенизация")
    row = 0
    for index, original in enumerate(originals):
        if not original and parts[index].strip():
            raise InvalidSource("Пустая токенизация источника")
        start = 0
        while True:
            if row >= len(mapping) or mapping[row] != index:
                raise InvalidSource("Потеряно окно")
            content = [
                token for token, special in zip(ids[row], masks[row], strict=True) if not special
            ]
            if content != original[start : start + width]:
                raise InvalidSource("Неполное покрытие источника")
            row += 1
            if start + width >= len(original):
                break
            start += width - stride
    if row != len(mapping) or row != len(ids) or row != len(masks):
        raise InvalidSource("Неверное число окон")


class Detector:
    def __init__(self, directory: Path, name: str) -> None:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        spec = MANIFEST["models"][name]
        verify_files(directory, spec["files"])
        self.name = name
        self.tokenizer: Any = AutoTokenizer.from_pretrained(
            directory, local_files_only=True, trust_remote_code=False
        )
        self.model: Any = (
            AutoModelForSequenceClassification.from_pretrained(
                directory,
                local_files_only=True,
                trust_remote_code=False,
                use_safetensors=True,
                dtype=torch.float32,
            )
            .to("cpu")
            .eval()
        )
        if (
            not self.tokenizer.is_fast
            or {str(k): v for k, v in self.model.config.id2label.items()} != spec["id2label"]
        ):
            raise ValueError("Некорректная схема модели")

    def score(self, parts: list[str], view: str) -> tuple[float, float, float]:
        import torch

        maximum = danger = insult = 0.0
        window, stride = MANIFEST["views"][view]
        source_batch = MANIFEST["source_batch"]
        window_batch = MANIFEST["runtime"]["window_batch"]
        with torch.inference_mode():
            for start in range(0, len(parts), source_batch):
                chunk = parts[start : start + source_batch]
                tokens = self.tokenizer(
                    chunk,
                    truncation=True,
                    max_length=window,
                    stride=stride,
                    return_overflowing_tokens=True,
                    return_special_tokens_mask=True,
                    padding=True,
                    return_tensors="pt",
                )
                mapping = tokens.pop("overflow_to_sample_mapping").tolist()
                check_coverage(self.tokenizer, chunk, mapping, tokens, window, stride)
                for i in range(0, len(mapping), window_batch):
                    batch = {k: v[i : i + window_batch] for k, v in tokens.items()}
                    output = self.model(**batch).logits
                    expected = len(MANIFEST["models"][self.name]["id2label"])
                    if (
                        output.shape != (min(window_batch, len(mapping) - i), expected)
                        or not torch.isfinite(output).all()
                    ):
                        raise ValueError("Некорректный выход модели")
                    if self.name == "smaug":
                        maximum = max(maximum, output[:, 0].sigmoid().max().item())
                        danger = max(danger, output[:, 5].sigmoid().max().item())
                        scores = output[:, MANIFEST["toxicity"]["insult_index"]].sigmoid().tolist()
                        for row, score in enumerate(scores):
                            if score > insult:
                                text = self.tokenizer.decode(
                                    batch["input_ids"][row], skip_special_tokens=True
                                )
                                if DIRECTED_ADDRESS.search(text.casefold()):
                                    insult = score
                    else:
                        maximum = max(maximum, output.softmax(dim=-1)[:, 1].max().item())
        return maximum, danger, insult


class SafetyRuntime:
    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self.lock = Lock()
        self.detectors: dict[str, Detector] = {}
        self.failed = False

    @property
    def ready(self) -> bool:
        return bool(self.detectors) and not self.failed

    def initialize(self) -> bool:
        with self.lock:
            if self.failed:
                return False
            if self.detectors:
                return True
            try:
                import torch

                if (
                    REPORTED_QUOTE_PATTERN.pattern != PREPROCESSING["reported"]
                    or EXTRA_REPORTED_QUOTE_PATTERN.pattern != PREPROCESSING["extra_toxicity_only"]
                ):
                    raise ValueError("Расхождение правил цитирования")
                if (
                    hashlib.sha256(
                        Path(__file__).with_name("attribution.py").read_bytes()
                    ).hexdigest()
                    != PREPROCESSING["attribution_sha256"]
                ):
                    raise ValueError("Расхождение версии определения автора речи")
                torch.set_num_threads(MANIFEST["runtime"]["threads"])
                if torch.get_num_interop_threads() != MANIFEST["runtime"]["interop_threads"]:
                    torch.set_num_interop_threads(MANIFEST["runtime"]["interop_threads"])
                self.detectors = {
                    name: Detector(self.directory / name, name) for name in MANIFEST["models"]
                }
            except Exception:
                self.failed = True
                self.detectors.clear()
                return False
            return True

    def _score(self, name: str, parts: list[str], view: str) -> tuple[float, float, float]:
        scores = self.detectors[name].score(parts, view)
        if len(scores) != 3 or any(
            not math.isfinite(value) or not 0 <= value <= 1 for value in scores
        ):
            raise ValueError("Некорректная оценка модели")
        return scores

    def _context_blocks(self, context: str, threshold: float) -> bool:
        parts = model_inputs([context], toxic=False)
        left = self._score("hpi", parts, "context")[0]
        right = self._score("gbv", parts, "context")[0]
        return math.sqrt(left * right) >= threshold

    def _toxicity_views(self, parts: list[str]) -> Iterator[bool]:
        settings = MANIFEST["toxicity"]
        for view, sources_for_view in (("context", parts), ("lines", lines(parts))):
            base, threat, insult = self._score("smaug", sources_for_view, view)
            yield (
                base >= settings["threshold"]
                or threat >= settings["threat_threshold"]
                or insult >= settings["directed_insult_threshold"]
            )

    def detect_output_toxicity(self, text: str) -> EscalationReason | None:
        """Check the entire assistant reply, including quoted speech."""
        if not self.initialize():
            return EscalationReason.SYSTEM_FALLBACK
        with self.lock:
            if self.failed:
                return EscalationReason.SYSTEM_FALLBACK
            try:
                parts = model_inputs([text], toxic=False)
                if not parts:
                    raise InvalidSource("Нет проверяемого ответа")
                if any(self._toxicity_views([part.casefold() for part in parts])):
                    return EscalationReason.TOXIC_CONTENT
                return None
            except InvalidSource:
                return EscalationReason.SYSTEM_FALLBACK
            except Exception:
                self.failed = True
                return EscalationReason.SYSTEM_FALLBACK

    def detect(
        self, sources: list[str], *, has_attachments: bool = False
    ) -> list[EscalationReason]:
        if not self.initialize():
            return [EscalationReason.SYSTEM_FALLBACK]
        reasons: list[EscalationReason] = []
        with self.lock:
            if self.failed:
                return [EscalationReason.SYSTEM_FALLBACK]
            try:
                parts = model_inputs(sources, toxic=False)
                if not parts:
                    raise InvalidSource("Нет проверяемых источников")
                toxic = model_inputs(sources, toxic=True)
                for blocked in self._toxicity_views(toxic):
                    if blocked and not reasons:
                        reasons.append(EscalationReason.TOXIC_CONTENT)
                additional = structured(parts)

                def injection(name: str) -> float:
                    return max(
                        self._score(name, parts, "context")[0],
                        self._score(name, additional, "context")[0],
                    )

                threshold = MANIFEST["injection"]["threshold"]
                left = injection("hpi")
                if math.sqrt(left) >= threshold and math.sqrt(left * injection("gbv")) >= threshold:
                    # Проверяем исходный текст целиком. Повторная оценка допустима
                    # только для однозначного вопроса без дополнительных источников.
                    context = (
                        status_question_context(sources[0])
                        if not reasons and len(sources) == 1 and not has_attachments
                        else None
                    )
                    if context is None or self._context_blocks(context, threshold):
                        reasons.append(EscalationReason.PROMPT_INJECTION)
            except InvalidSource:
                reasons.append(EscalationReason.SYSTEM_FALLBACK)
            except Exception:
                self.failed = True
                reasons.append(EscalationReason.SYSTEM_FALLBACK)
        return reasons


_runtime: SafetyRuntime | None = None
_runtime_lock = Lock()


def configured_runtime(mode: str | None = None) -> SafetyRuntime | None:
    mode = mode if mode is not None else os.environ.get("AGENT_SAFETY_MODE", "required")
    if mode == "rules_only":
        return None
    if mode != "required":
        raise ValueError("Некорректный AGENT_SAFETY_MODE")
    directory = Path(os.environ.get("AGENT_SAFETY_WEIGHTS", "artifacts/safety")).resolve()
    global _runtime
    with _runtime_lock:
        if _runtime is None:
            _runtime = SafetyRuntime(directory)
        elif _runtime.directory != directory:
            raise ValueError("Для смены моделей требуется перезапуск процесса")
        return _runtime
