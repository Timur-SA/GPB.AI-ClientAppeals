"""Разбиение мультиинтентного обращения на отдельные вопросы.

Гибридная схема: явные маркеры нового вопроса («также», «кроме того», «а ещё»,
перечисления) режутся правилами; остальные границы при наличии артефакта
TF-IDF-классификатора решает модель. Без артефакта работает только правила.
"""

from __future__ import annotations

import os
import pickle
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Protocol

_PII_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\b\d{2}[./]\d{2}[./]\d{4}\b"), " <date> "),
    (re.compile(r"\b\d{5}\*+\d{4}\b"), " <account> "),
    (re.compile(r"\*{2,}\s*\d{4}\b"), " <card> "),
    (re.compile(r"(?:\+7|8)[ -]?\(?\d{3}\)?[ -]?\d{3}[ -]?\d{2}[ -]?\d{2}\b"), " <phone> "),
    (re.compile(r"[\w.+-]+@[\w.-]+\.\w+"), " <email> "),
    (re.compile(r"\d+(?:[ \u00a0]\d{3})*(?:[.,]\d+)?\s*(?:₽|руб\.?)"), " <sum> "),
    (re.compile(r"\b\d{4,}\b"), " <num> "),
)


def normalize_text(text: str) -> str:
    result = str(text).lower()
    for pattern, replacement in _PII_PATTERNS:
        result = pattern.sub(replacement, result)
    return re.sub(r"\s+", " ", result).strip()


SENTENCE_END = re.compile(r"[.!?…]+(?=\s|$)")
CONNECTORS = (
    "и",
    "а",
    "но",
    "или",
    "также",
    "ещё",
    "еще",
    "заодно",
    "одновременно",
    "кстати",
    "кроме",
    "плюс",
    "дополнительно",
    "вдобавок",
)
CONNECTOR_RE = re.compile(
    r"(?<![\w-])(?P<conn>" + "|".join(sorted(CONNECTORS, key=len, reverse=True)) + r")(?![\w-])",
    re.IGNORECASE,
)
PHRASE_STARTS = re.compile(
    r"(?<![\w-])(?P<phrase>а\s+ещё|а\s+еще|и\s+ещё|и\s+еще|а\s+также|кроме\s+того|кроме\s+этого|"
    r"к\s+тому\s+же|в\s+добавок|плюс\s+к\s+этому)(?![\w-])",
    re.IGNORECASE,
)
CLAUSE_START_CONNECTORS = frozenset({"и", "а", "но", "или"})
COMMA_STOP_WORDS = frozenset(
    {
        "что",
        "чтобы",
        "как",
        "где",
        "когда",
        "какой",
        "какая",
        "какое",
        "какие",
        "каких",
        "который",
        "которая",
        "которое",
        "которые",
        "почему",
        "зачем",
        "сколько",
        "кто",
        "куда",
        "откуда",
        "если",
        "хотя",
        "поскольку",
        "пока",
        "чем",
        "ли",
        "же",
        "бы",
        "пожалуйста",
        "это",
        "кстати",
        "например",
        "то",
    }
)
WORD_RE = re.compile(r"[\w-]+", re.UNICODE)

RULE_SPLIT_START = re.compile(
    r"^\s*(?:а\s+ещ[её]|и\s+ещ[её]|а\s+также|также|кроме\s+(?:того|этого)|"
    r"к\s+тому\s+же|заодно|одновременно|кстати|дополнительно|вдобавок|плюс|"
    r"ещ[её]|во-первых|во-вторых|в-третьих|в-четв[её]ртых|наконец|"
    r"отдельно|отдельный\s+вопрос)\b",
    re.IGNORECASE,
)
RULE_SENTENCE_CONJUNCTION = re.compile(r"^\s*(?:и|а)\s+\S", re.IGNORECASE)
RULE_QUESTION_START = re.compile(
    r"^\s*(?:как(?:ой|ая|ое|ие|их)?|где|когда|почему|зачем|сколько|что|кто|"
    r"куда|откуда|можно\s+ли|подскажите|расскажите|скажите|уточните|помогите|"
    r"объясните|проверьте|прошу|хочу\s+узнать|нужно\s+узнать|нужна\s+информация)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Boundary:
    offset: int
    left: str
    right: str
    flags: tuple[str, ...]


@dataclass(frozen=True)
class BoundaryDecision:
    offset: int
    source: str
    score: float | None = None


@dataclass(frozen=True)
class SplitResult:
    parts: tuple[str, ...]
    boundaries: tuple[BoundaryDecision, ...] = ()

    @property
    def is_multi(self) -> bool:
        return len(self.parts) >= 2


class BoundaryScorer(Protocol):
    def score(self, features: str) -> float: ...


def _word_at(text: str, pos: int) -> str:
    match = WORD_RE.match(text, pos)
    return match.group(0).casefold() if match else ""


def boundary_candidates(text: str) -> list[Boundary]:
    """Кандидатные границы: после .!?…, перед связками и на значимых запятых."""
    offsets: dict[int, set[str]] = {}
    phrase_spans: set[int] = set()
    phrase_ranges: list[tuple[int, int]] = []
    for match in PHRASE_STARTS.finditer(text):
        pos = match.start()
        if pos == 0 or text[:pos].strip() == "":
            continue
        phrase_spans.add(pos)
        phrase_ranges.append((match.start(), match.end()))
        offsets.setdefault(pos, set()).add("CONJ")

    for match in SENTENCE_END.finditer(text):
        pos = match.end()
        while pos < len(text) and text[pos].isspace():
            pos += 1
        if pos < len(text):
            offsets.setdefault(pos, set()).add("SENT")

    for index, char in enumerate(text):
        if char not in ",;":
            continue
        pos = index + 1
        while pos < len(text) and text[pos].isspace():
            pos += 1
        if pos >= len(text) or text[pos] in ".,!?…":
            continue
        if pos in phrase_spans:
            offsets.setdefault(pos, set()).add("COMMA")
            continue
        if _word_at(text, pos) in COMMA_STOP_WORDS:
            continue
        offsets.setdefault(pos, set()).add("COMMA")

    for match in CONNECTOR_RE.finditer(text):
        pos = match.start()
        if pos == 0 or text[:pos].strip() == "":
            continue
        if any(start <= pos < end for start, end in phrase_ranges):
            continue
        prefix = text[:pos].rstrip()
        sentence_start = bool(prefix) and prefix[-1] in "?!."
        comma_start = bool(prefix) and prefix[-1] in ",;:"
        if match.group("conn").casefold() not in CLAUSE_START_CONNECTORS and not (
            sentence_start or comma_start
        ):
            continue
        offsets.setdefault(pos, set()).add("SENT_CONJ" if sentence_start else "CONJ")

    ordered = sorted(offsets)
    filtered: list[int] = []
    for pos in ordered:
        if filtered and not text[filtered[-1] : pos].strip(" ,;:—-"):
            continue
        filtered.append(pos)

    result: list[Boundary] = []
    for index, pos in enumerate(filtered):
        left_start = filtered[index - 1] if index > 0 else 0
        right_end = filtered[index + 1] if index + 1 < len(filtered) else len(text)
        result.append(
            Boundary(
                offset=pos,
                left=text[left_start:pos].strip(),
                right=text[pos:right_end].strip(),
                flags=tuple(sorted(offsets[pos])),
            )
        )
    return result


def rule_split(boundary: Boundary) -> bool:
    """Правило: явный маркер, связка или два соседних вопроса."""
    if RULE_SPLIT_START.match(boundary.right):
        return True
    if "SENT" not in boundary.flags:
        return False
    if RULE_SENTENCE_CONJUNCTION.match(boundary.right) is not None:
        return True
    left = boundary.left.rstrip()
    right = boundary.right.strip()
    return left.endswith("?") and (
        right.endswith("?") or RULE_QUESTION_START.match(right) is not None
    )


def _head(text: str, n: int = 3) -> str:
    return " ".join(re.findall(r"\w+", text.lower())[:n])


def _tail(text: str, n: int = 2) -> str:
    return " ".join(re.findall(r"\w+", text.lower())[-n:])


def boundary_features(boundary: Boundary) -> str:
    left = normalize_text(boundary.left)
    right = normalize_text(boundary.right)
    flags = " ".join(boundary.flags)
    return f"{flags} || {left} || {right} || {_head(boundary.right)} || {_tail(boundary.left)}"


class TfidfBoundaryScorer:
    """Скорер границы поверх обученного sklearn-пайплайна (TF-IDF + линейная модель)."""

    def __init__(self, pipeline: Any, threshold: float = 0.5) -> None:
        self.pipeline: Any = pipeline
        self.threshold = threshold

    def score(self, features: str) -> float:
        clf = getattr(self.pipeline, "named_steps", {}).get("clf")
        if clf is not None and hasattr(clf, "predict_proba"):
            return float(self.pipeline.predict_proba([features])[0, 1])
        decision = float(self.pipeline.decision_function([features])[0])
        return 1.0 / (1.0 + pow(2.718281828, -decision))


@lru_cache(maxsize=4)
def load_boundary_scorer(path: str) -> BoundaryScorer | None:
    source = Path(path)
    if not source.is_file():
        return None
    try:
        with source.open("rb") as stream:
            payload = pickle.load(stream)
    except (
        OSError,
        EOFError,
        pickle.UnpicklingError,
        AttributeError,
        ValueError,
        ImportError,
        ModuleNotFoundError,
    ):
        return None
    if isinstance(payload, dict):
        pipeline = payload.get("pipeline")
        threshold = float(payload.get("threshold", 0.5))
    else:
        pipeline, threshold = payload, 0.5
    if pipeline is None:
        return None
    return TfidfBoundaryScorer(pipeline, threshold)


DEFAULT_SPLITTER_THRESHOLD = 0.5


class Splitter:
    def __init__(
        self,
        scorer: BoundaryScorer | None = None,
        *,
        threshold: float = DEFAULT_SPLITTER_THRESHOLD,
        ml_min_score: float | None = None,
    ) -> None:
        self.scorer = scorer
        self.threshold = threshold
        self.ml_min_score = ml_min_score

    def split(self, text: str) -> SplitResult:
        stripped = text.strip()
        if not stripped:
            return SplitResult((stripped,))
        boundaries = boundary_candidates(stripped)
        decisions: list[BoundaryDecision] = []
        for boundary in boundaries:
            if rule_split(boundary):
                decisions.append(BoundaryDecision(boundary.offset, "rule"))
                continue
            if self.scorer is None:
                continue
            score = self.scorer.score(boundary_features(boundary))
            decision_threshold = self.ml_min_score or self.threshold
            if score >= decision_threshold:
                decisions.append(BoundaryDecision(boundary.offset, "ml", round(score, 4)))
        if not decisions:
            return SplitResult((stripped,))
        parts: list[str] = []
        previous = 0
        for decision in decisions:
            part = stripped[previous : decision.offset].strip().rstrip(",;").strip()
            if part:
                parts.append(part)
            previous = decision.offset
        tail = stripped[previous:].strip()
        if tail:
            parts.append(tail)
        if len(parts) < 2:
            return SplitResult((stripped,))
        return SplitResult(tuple(parts), tuple(decisions))


class RuleSplitter(Splitter):
    def __init__(self) -> None:
        super().__init__(scorer=None)


def default_splitter() -> Splitter:
    artifact = os.environ.get("SPLITTER_ARTIFACT")
    scorer = load_boundary_scorer(artifact) if artifact else None
    if scorer is None:
        return RuleSplitter()
    threshold = float(os.environ.get("SPLITTER_THRESHOLD", str(DEFAULT_SPLITTER_THRESHOLD)))
    return Splitter(scorer=scorer, threshold=threshold)
