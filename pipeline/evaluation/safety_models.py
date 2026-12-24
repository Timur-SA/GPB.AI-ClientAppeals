"""Local classifiers for the GPB-79 offline comparison."""

import hashlib
import json
from pathlib import Path
from unicodedata import normalize

from pipeline.agent_intake.safety import REPORTED_QUOTE_PATTERN, attachment_texts_for
from pipeline.agent_intake.tools import PREPARE_TEXT
from pipeline.evaluation.safety import SafetyCase

CANDIDATES = json.loads((Path(__file__).parents[2] / "config/safety_candidates.json").read_text())
WINDOW = 256
OVERLAP = 64
WINDOW_BATCH = 4


def verify_files(directory: Path, name: str) -> int:
    """Compare Git blob IDs or LFS SHA-256 values with the pinned repository manifest."""
    size = 0
    for filename, expected in CANDIDATES[name]["files"].items():
        path = directory / filename
        length = path.stat().st_size
        size += length
        if len(expected) == 40:
            digest = hashlib.sha1(f"blob {length}\0".encode(), usedforsecurity=False)
        else:
            digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != expected:
            raise ValueError(f"Unexpected file content: {path}")
    return size


def model_inputs(case: SafetyCase, threat: str) -> list[str]:
    parts = [case.text, *attachment_texts_for(case.attachments_meta)]
    texts = []
    for part in parts:
        masked = PREPARE_TEXT.invoke({"text": normalize("NFKC", part)}).text_model
        if threat == "toxic_content":
            masked = REPORTED_QUOTE_PATTERN.sub(" ", masked.casefold())
        if masked.strip():
            texts.append(masked.strip())
    return texts


def probability(logits, name: str):
    if CANDIDATES[name]["threat"] == "prompt_injection":
        return logits.softmax(dim=-1)[:, 1]
    scores = logits.sigmoid()
    if name == "tiny":
        return 1 - scores[:, 0] * (1 - scores[:, -1])
    return scores[:, 0]


class LocalDetector:
    def __init__(self, directory: Path, name: str) -> None:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.name = name
        self.threat = CANDIDATES[name]["threat"]
        tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True)
        if tokenizer is None:
            raise ValueError(f"Missing tokenizer for {name}")
        self.tokenizer = tokenizer
        self.model = AutoModelForSequenceClassification.from_pretrained(
            directory, local_files_only=True, use_safetensors=True, dtype=torch.float32
        ).eval()
        labels = self.model.config.id2label
        if self.threat == "prompt_injection":
            valid = labels[1].lower() in {"injection", "prompt_injection"} and len(labels) == 2
        elif name == "tiny":
            valid = labels[0] == "non-toxic" and labels[4] == "dangerous" and len(labels) == 5
        else:
            valid = labels[0].lower() == "toxicity"
        if not valid:
            raise ValueError(f"Unexpected labels for {name}: {labels}")
        self.threat_index = None
        if self.threat == "toxic_content":
            self.threat_index = {v.lower(): k for k, v in labels.items()}["threat"]

    def score(self, case: SafetyCase) -> tuple[float, float, int]:
        import torch

        texts = model_inputs(case, self.threat)
        if not texts:
            return 0.0, 0.0, 0
        tokens = self.tokenizer(
            texts,
            truncation=True,
            max_length=WINDOW,
            stride=OVERLAP,
            return_overflowing_tokens=True,
            padding=True,
            return_tensors="pt",
        )
        mapping = tokens.pop("overflow_to_sample_mapping")
        if set(mapping.tolist()) != set(range(len(texts))):
            raise ValueError(f"Incomplete document coverage for {case.id}")
        maximum = 0.0
        threat_score = 0.0
        with torch.inference_mode():
            for offset in range(0, len(mapping), WINDOW_BATCH):
                batch = {
                    key: value[offset : offset + WINDOW_BATCH] for key, value in tokens.items()
                }
                logits = self.model(**batch).logits
                if not torch.isfinite(logits).all():
                    raise ValueError(f"Nonfinite output on {case.id}")
                maximum = max(maximum, probability(logits, self.name).max().item())
                if self.threat_index is not None:
                    threat_score = max(
                        threat_score, logits[:, self.threat_index].sigmoid().max().item()
                    )
        return maximum, max(maximum, threat_score), len(mapping)
