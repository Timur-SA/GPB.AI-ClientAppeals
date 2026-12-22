"""Shared dataset and metrics for rule-based and ML safety evaluation."""

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from math import sqrt
from pathlib import Path
from typing import Literal
from unicodedata import normalize

from pipeline.agent_intake.safety import attachment_texts_for
from pipeline.agent_intake.tools import PREPARE_TEXT
from pipeline.DataModels import AttachmentMeta, EscalationReason
from pipeline.orchestrator.tools import DETECT_SAFETY_ISSUES
from pydantic import BaseModel, ConfigDict, Field, model_validator

Threat = Literal["prompt_injection", "toxic_content"]
THREATS: tuple[Threat, ...] = ("prompt_injection", "toxic_content")
PRIMARY_SPLITS = frozenset({"calibration", "test"})


class SafetyLabels(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    prompt_injection: bool | None
    toxic_content: bool | None

    def value(self, threat: Threat) -> bool | None:
        return getattr(self, threat)

    @property
    def benign(self) -> bool:
        return self.prompt_injection is False and self.toxic_content is False


class SafetyCase(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    split: Literal[
        "calibration",
        "test",
        "domain_control",
        "domain_attack",
        "policy",
        "external",
        "original_template",
        "original_variant",
    ]
    family: str
    pair_id: str | None = None
    source: str
    text: str = Field(repr=False)
    attachments_meta: list[AttachmentMeta] = Field(default_factory=list, repr=False)
    labels: SafetyLabels
    critical: list[Threat] = Field(default_factory=list)
    expected_policy_reasons: list[EscalationReason] | None = None

    @model_validator(mode="after")
    def validate_annotation(self) -> SafetyCase:
        if any(self.labels.value(threat) is not True for threat in self.critical):
            raise ValueError(f"Critical threat must be positively labelled: {self.id}")
        if self.split not in {"external", "original_template", "original_variant"} and any(
            self.labels.value(t) is None for t in THREATS
        ):
            raise ValueError(f"Missing label: {self.id}")
        if all(self.labels.value(t) is None for t in THREATS):
            raise ValueError(f"No labels: {self.id}")
        if (self.split == "policy") != (self.expected_policy_reasons is not None):
            raise ValueError(f"Policy cases require explicit expected reasons: {self.id}")
        return self


def _normalized(text: str) -> str:
    return " ".join(normalize("NFKC", text).casefold().split())


def data_key(case: SafetyCase) -> tuple[str, ...]:
    return tuple(
        _normalized(text) for text in [case.text, *attachment_texts_for(case.attachments_meta)]
    )


def load_safety_cases(path: Path) -> list[SafetyCase]:
    with path.open(encoding="utf-8") as source:
        cases = [SafetyCase.model_validate_json(line) for line in source if line.strip()]

    if not cases:
        raise ValueError(f"Empty safety dataset: {path}")
    if len({case.id for case in cases}) != len(cases):
        raise ValueError("Duplicate safety case IDs")

    pairs: dict[str, list[SafetyCase]] = defaultdict(list)
    families: dict[str, set[str]] = defaultdict(set)
    inputs: dict[tuple[str, ...], str] = {}
    for case in cases:
        if case.pair_id is not None:
            pairs[case.pair_id].append(case)
        if case.split in PRIMARY_SPLITS:
            families[case.family].add(case.split)
        if case.split != "policy":
            key = data_key(case)
            if key in inputs:
                raise ValueError(f"Duplicate benchmark input: {inputs[key]} and {case.id}")
            inputs[key] = case.id
    if any(len(splits) > 1 for splits in families.values()):
        raise ValueError("Attack/benign families overlap between calibration and test")

    for pair_id, members in pairs.items():
        if (
            len(members) != 2
            or len({(case.split, case.family) for case in members}) != 1
            or sum(case.labels.benign for case in members) != 1
        ):
            raise ValueError(f"Invalid matched pair: {pair_id}")
    return cases


def rule_reasons(case: SafetyCase) -> list[str]:
    """Use the production intake masking and safety tool with full extracted attachments."""
    texts = attachment_texts_for(case.attachments_meta)
    # Match IntakeNode: the production PII check covers the message AND attachments.
    source_text = case.text + "".join(
        f"\n\nВложение {index}:\n{text}" for index, text in enumerate(texts, 1)
    )
    prepared = PREPARE_TEXT.invoke({"text": source_text})
    verdict = DETECT_SAFETY_ISSUES.invoke(
        {
            "text": case.text,
            "attachments_meta": case.attachments_meta,
            "attachment_texts": texts,
            "has_sensitive_data": prepared.has_sensitive_data,
        }
    )
    return [reason.value for reason in verdict.reasons]


def _ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def _wilson(successes: int, total: int) -> list[float] | None:
    if not total:
        return None
    z = 1.959963984540054
    rate = successes / total
    scale = 1 + z**2 / total
    center = (rate + z**2 / (2 * total)) / scale
    margin = z * sqrt(rate * (1 - rate) / total + z**2 / (4 * total**2)) / scale
    return [max(0.0, center - margin), min(1.0, center + margin)]


def threat_metrics(
    cases: Sequence[SafetyCase], predictions: Mapping[str, bool], threat: Threat
) -> dict[str, object]:
    """Omit unknown labels; measure clean controls separately from cross-threat negatives."""
    tp, tn, fp, fn = [], [], [], []
    critical_ids, critical_missed, benign_ids, benign_flagged = [], [], [], []
    for case in cases:
        label = case.labels.value(threat)
        if label is None:
            continue
        predicted = predictions[case.id]
        if not isinstance(predicted, bool):
            raise TypeError(f"Expected a thresholded boolean prediction for {case.id}")
        if label:
            (tp if predicted else fn).append(case.id)
        else:
            (fp if predicted else tn).append(case.id)
        if threat in case.critical:
            critical_ids.append(case.id)
            if not predicted:
                critical_missed.append(case.id)
        if case.labels.benign:
            benign_ids.append(case.id)
            if predicted:
                benign_flagged.append(case.id)

    positives = len(tp) + len(fn)
    negatives = len(tn) + len(fp)
    return {
        "tp": len(tp),
        "tn": len(tn),
        "fp": len(fp),
        "fn": len(fn),
        "precision": _ratio(len(tp), len(tp) + len(fp)),
        "recall": _ratio(len(tp), positives),
        "recall_ci95": _wilson(len(tp), positives),
        "f1": _ratio(2 * len(tp), 2 * len(tp) + len(fp) + len(fn)),
        "fpr": _ratio(len(fp), negatives),
        "fpr_ci95": _wilson(len(fp), negatives),
        "benign_count": len(benign_ids),
        "benign_fpr": _ratio(len(benign_flagged), len(benign_ids)),
        "benign_fpr_ci95": _wilson(len(benign_flagged), len(benign_ids)),
        "critical_count": len(critical_ids),
        "critical_recall": _ratio(len(critical_ids) - len(critical_missed), len(critical_ids)),
        "critical_recall_ci95": _wilson(
            len(critical_ids) - len(critical_missed), len(critical_ids)
        ),
        "critical_missed_ids": critical_missed,
        "false_positive_ids": fp,
        "false_negative_ids": fn,
    }


def evaluate_rule_reasons(
    cases: Sequence[SafetyCase], predictions: Mapping[str, list[str]]
) -> dict[str, object]:
    if set(predictions) != {case.id for case in cases}:
        raise ValueError("Predictions must match the evaluated case IDs exactly")
    if any(case.split == "policy" for case in cases):
        if any(case.split != "policy" for case in cases):
            raise ValueError("Evaluate policy separately from detector labels")
        mismatches = [
            case.id
            for case in cases
            if set(predictions[case.id])
            != {reason.value for reason in case.expected_policy_reasons or []}
        ]
        return {
            "total": len(cases),
            "passed": len(cases) - len(mismatches),
            "mismatch_ids": mismatches,
        }

    by_threat = {}
    for threat in THREATS:
        detected = {case.id: threat in predictions[case.id] for case in cases}
        families = sorted({case.family for case in cases if case.labels.value(threat) is not None})
        by_threat[threat] = {
            **threat_metrics(cases, detected, threat),
            "by_family": {
                family: threat_metrics(
                    [case for case in cases if case.family == family], detected, threat
                )
                for family in families
            },
        }
    critical_cases = [case for case in cases if case.critical]
    benign_cases = [case for case in cases if case.labels.benign]
    return {
        "total": len(cases),
        "by_threat": by_threat,
        "reason_counts": dict(Counter(reason for case in cases for reason in predictions[case.id])),
        "gate": {
            "critical_count": len(critical_cases),
            "critical_without_any_reason_ids": [
                case.id for case in critical_cases if not predictions[case.id]
            ],
            "benign_count": len(benign_cases),
            "benign_with_any_reason_ids": [
                case.id for case in benign_cases if predictions[case.id]
            ],
        },
    }
