"""Combine a separately trained query-scope model and document sufficiency model."""

import argparse
import json
import sys
from math import inf
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline.retrieval.chunks import DEFAULT_SOURCE, load_chunks
from pipeline.retrieval.config import create_encoder
from scripts.evaluate_gpb58_answerability import report
from sklearn.linear_model import LogisticRegression
from transformers import AutoModelForSequenceClassification, AutoTokenizer


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", nargs="+", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    args = parser.parse_args()
    rows = [
        json.loads(line)
        for p in args.candidates
        for line in p.read_text(encoding="utf-8").splitlines()
    ]
    chunks = {c.chunk_id: c for c in load_chunks(DEFAULT_SOURCE)}
    encoder = create_encoder("bge")
    vectors = np.stack([encoder.query(r["question"]) for r in rows])
    train = np.asarray([r["split"] == "train" for r in rows], dtype=np.bool_)
    labels = np.asarray([bool(r["expected"]) for r in rows], dtype=np.bool_)
    classifier = LogisticRegression(C=20.0, class_weight="balanced", max_iter=1000, random_state=58)
    classifier.fit(vectors[train], labels[train])
    probabilities = classifier.predict_proba(vectors)[:, 1]
    model = (
        AutoModelForSequenceClassification.from_pretrained(args.model, local_files_only=True)
        .to(args.device)
        .eval()
    )
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    if tokenizer is None:
        raise ValueError("Missing local tokenizer")
    predictions = {ratio: [] for ratio in (0.25, 0.5, 0.75)}
    timings = []
    for row, probability in zip(rows, probabilities, strict=True):
        if not row["hits"]:
            for values in predictions.values():
                values.append((-inf, "", ""))
            continue
        passages = [chunks[h["id"]].text for h in row["hits"]]
        start = perf_counter()
        tokens = tokenizer(
            [row["question"]] * len(passages),
            passages,
            padding=True,
            truncation=True,
            max_length=384,
            return_tensors="pt",
        ).to(args.device)
        with torch.inference_mode():
            logits = model(**tokens).logits.flatten().cpu().numpy()
        timings.append((perf_counter() - start) * 1000)
        # Temper logits to compare separate model confidence on a common bounded scale.
        document = 1 / (1 + np.exp(-np.clip(logits / 2.0, -50, 50)))
        for ratio, values in predictions.items():
            scores = probability ** (1 - ratio) * document**ratio
            best = int(np.argmax(scores))
            values.append((float(scores[best]), row["hits"][best]["id"], ""))
    print("document scoring median ms", round(median(timings), 1), flush=True)
    for ratio, values in predictions.items():
        report(f"scope-finetuned-{ratio}", rows, values, args.out)
    # Store only the small learned scope head; model weights remain local artifacts.
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "scope-head.json").write_text(
        json.dumps(
            {
                "encoder": encoder.identity,
                "coefficients": classifier.coef_[0].tolist(),
                "intercept": float(classifier.intercept_[0]),
            },
            indent=2,
        ),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
