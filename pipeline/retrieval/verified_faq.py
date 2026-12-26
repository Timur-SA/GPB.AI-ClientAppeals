"""Reviewed questions and full-utterance grammars for search candidates."""

import hashlib
import re
from datetime import UTC, date, datetime
from pathlib import Path
from unicodedata import normalize

from pipeline.DataModels import Classification
from pipeline.retrieval.chunks import Chunk
from pipeline.retrieval.constraints import covers_quantitative_constraints
from pipeline.retrieval.handbook import excerpt
from pydantic import BaseModel, ConfigDict, TypeAdapter


def normalize_question(text: str) -> str:
    folded = normalize("NFKC", text).casefold().replace("ё", "е")
    return " ".join(folded.split()).strip(" ?!.")


# Strip only a closed set of greetings and requests for information.
# Negation, qualifiers, numbers, punctuation inside the query and every
# remaining word must be consumed by the card's own grammar.
_COURTESY = re.compile(
    r"^(?:(?:здравствуйте|добрый день|добрый вечер)[!.,]? )?"
    r"(?:(?:подскажите|скажите|уточните)(?:,? пожалуйста)?,? )?"
)


class FAQCard(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    faq_id: str
    intent: str
    category: str
    approved_questions: tuple[str, ...]
    equivalent_pattern: str | None = None
    product: str
    required_slots: tuple[str, ...]
    forbidden_contexts: tuple[str, ...]
    source_chunk_id: str
    version: str
    valid_from: date
    valid_to: date | None
    answer: str
    evidence: str
    source_sha256: str

    def equivalent(self, text: str) -> bool:
        return (
            self.equivalent_pattern is not None
            and re.fullmatch(self.equivalent_pattern, _COURTESY.sub("", text, count=1)) is not None
        )

    def applicable(self, query: str, classification: Classification, today: date) -> bool:
        text = normalize_question(query)
        return (
            self.valid_from <= today
            and (self.valid_to is None or today <= self.valid_to)
            and (classification.category, classification.subcategory)
            == (self.category, self.intent)
            and classification.taxonomy_valid
            and (
                any(text == normalize_question(q) for q in self.approved_questions)
                or self.equivalent(text)
            )
            and all(re.search(pattern, text) for pattern in self.required_slots)
            and not any(re.search(pattern, text) for pattern in self.forbidden_contexts)
        )

    def supports(self, query: str, source: Chunk) -> bool:
        return (
            (source.chunk_id, source.product, source.version)
            == (self.source_chunk_id, self.product, self.version)
            and source.date <= self.valid_from
            and hashlib.sha256(source.model_dump_json().encode()).hexdigest() == self.source_sha256
            and self.answer == self.evidence.replace(" | ", " — ", 1)
            and self.evidence in source.text
            and covers_quantitative_constraints(query, source)
        )


_RULES = Path(__file__).with_name("approved_faq.json").read_bytes()
RULE_REVISION = "reviewed-v2:" + hashlib.sha256(_RULES).hexdigest()
CARDS = TypeAdapter(tuple[FAQCard, ...]).validate_json(_RULES)
_INDEX: dict[str, FAQCard] = {}
for card in CARDS:
    for question in card.approved_questions:
        key = normalize_question(question)
        if not key or key in _INDEX:
            raise ValueError("Empty or ambiguous reviewed question")
        _INDEX[key] = card


def exact_question(query: str) -> bool:
    return normalize_question(query) in _INDEX


def match_card(query: str, classification: Classification | None) -> FAQCard | None:
    if classification is None:
        return None
    text = normalize_question(query)
    card = _INDEX.get(text)
    if not card:
        # Reject ambiguous mappings before applying the predicted category.
        candidates = [entry for entry in CARDS if entry.equivalent(text)]
        if len(candidates) != 1:
            return None
        card = candidates[0]
    if card.applicable(query, classification, datetime.now(UTC).date()):
        return card
    return None


def reviewed_excerpt(source: Chunk) -> str | None:
    """A reviewed primary-document quote may serve as a deterministic FAQ body."""
    if "~" in source.chunk_id:
        return excerpt(source)
    today = datetime.now(UTC).date()
    for entry in CARDS:
        if (
            entry.source_chunk_id == source.chunk_id
            and entry.valid_from <= today
            and (entry.valid_to is None or today <= entry.valid_to)
            and entry.supports(entry.approved_questions[0], source)
        ):
            return entry.answer
    return None


def question_core(query: str) -> str:
    question = normalize_question(query)
    return re.sub(r"^(?:подскажите|скажите|уточните)(?:,? пожалуйста)?,? +", "", question)


def live_candidate(
    query: str, classification: Classification | None, source: Chunk
) -> FAQCard | None:
    """Only a constrained paraphrase may proceed to independent live verification."""
    question = normalize_question(query)
    core = question_core(query)
    # Do not extend the separate live generation contract to new grammars.
    if not exact_question(core):
        return None
    card = match_card(core, classification)
    return card if core != question and card and card.supports(question, source) else None
