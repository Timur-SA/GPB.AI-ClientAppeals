"""Fine-tune a local MiniLM on document sufficiency labels, independently of retrieval."""

import argparse
import json
from math import inf, nextafter
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch
from pipeline.retrieval.chunks import DEFAULT_SOURCE, load_chunks
from pipeline.retrieval.reranker import EnglishRussianMiniLMReranker
from scripts.evaluate_gpb58_answerability import metrics, report
from torch.nn.functional import binary_cross_entropy_with_logits


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", nargs="+", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", choices=("cpu", "mps"), default="cpu")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("Positive training parameters required")
    torch.manual_seed(58)
    torch.set_num_threads(4)
    rng = np.random.default_rng(58)
    rows = [
        json.loads(line)
        for path in args.candidates
        for line in path.read_text(encoding="utf-8").splitlines()
    ]
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate case IDs")
    chunks = {c.chunk_id: c for c in load_chunks(DEFAULT_SOURCE)}
    runtime = EnglishRussianMiniLMReranker()
    model = runtime.model.to(args.device)
    if args.device == "mps":
        model.set_attn_implementation("eager")  # MPS SDPA does not support training dropout.
    tokenizer = runtime.tokenizer
    # Retain general semantic representations; adapt upper transformer blocks and head.
    for parameter in model.base_model.parameters():
        parameter.requires_grad_(False)
    for layer in model.base_model.encoder.layer[-6:]:
        for parameter in layer.parameters():
            parameter.requires_grad_(True)
    train = [
        (r["question"], chunks[h["id"]].text, float(h["id"] in r["expected"]))
        for r in rows
        if r["split"] == "train"
        for h in r["hits"]
    ]
    positives = sum(label for _, _, label in train)
    if not 0 < positives < len(train):
        raise ValueError("Training requires both positive and negative pairs")
    pos_weight = torch.tensor((len(train) - positives) / positives, device=args.device)
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=2e-5, weight_decay=0.01
    )
    args.out.mkdir(parents=True, exist_ok=True)

    def encode(questions: list[str], contexts: list[str]):
        return tokenizer(
            questions, contexts, padding=True, truncation=True, max_length=384, return_tensors="pt"
        ).to(args.device)

    def predict(selected: list[dict]) -> list[tuple[float, str, str]]:
        model.eval()
        result = []
        for row in selected:
            if not row["hits"]:
                result.append((-inf, "", ""))
                continue
            passages = [chunks[h["id"]].text for h in row["hits"]]
            with torch.inference_mode():
                logits = (
                    model(**encode([row["question"]] * len(passages), passages))
                    .logits.flatten()
                    .cpu()
                    .tolist()
                )
            best = max(range(len(logits)), key=logits.__getitem__)
            result.append((float(logits[best]), row["hits"][best]["id"], ""))
        return result

    calibration = [r for r in rows if r["split"] == "calibration"]
    best_quality = (-1, -1.0)
    best_epoch = 0
    checkpoint = args.out / "model"
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = rng.permutation(len(train))
        losses = []
        start = perf_counter()
        for offset in range(0, len(order), args.batch_size):
            batch = [train[i] for i in order[offset : offset + args.batch_size]]
            questions, contexts, labels = zip(*batch, strict=True)
            target = torch.tensor(labels, dtype=torch.float32, device=args.device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(**encode(list(questions), list(contexts))).logits.flatten()
            loss = binary_cross_entropy_with_logits(logits, target, pos_weight=pos_weight)
            if not torch.isfinite(loss):
                raise ValueError("Non-finite training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        predictions = predict(calibration)
        false_scores = [
            p[0]
            for r, p in zip(calibration, predictions, strict=True)
            if p[1] and p[1] not in r["expected"]
        ]
        threshold = nextafter(max(false_scores), inf) if false_scores else -inf
        measured = metrics(calibration, predictions, threshold, "calibration")
        # Prefer coverage at zero calibration errors, then separation between correct and incorrect scores.
        good_scores = [
            p[0] for r, p in zip(calibration, predictions, strict=True) if p[1] in r["expected"]
        ]
        separation = (
            float(np.mean(good_scores) - np.mean(false_scores))
            if good_scores and false_scores
            else 0.0
        )
        quality = (measured["correct"], separation)
        print(
            f"epoch {epoch}: loss={np.mean(losses):.4f}, sec={perf_counter() - start:.1f}, threshold={threshold:.4f}, calibration={measured}",
            flush=True,
        )
        if quality > best_quality:
            best_quality = quality
            best_epoch = epoch
            model.save_pretrained(checkpoint, safe_serialization=True)
            tokenizer.save_pretrained(checkpoint)
    from transformers import AutoModelForSequenceClassification

    model = (
        AutoModelForSequenceClassification.from_pretrained(checkpoint, local_files_only=True)
        .to(args.device)
        .eval()
    )
    print("Selected epoch", best_epoch, flush=True)
    timings = []
    predictions = []
    for row in rows:
        start = perf_counter()
        predictions.extend(predict([row]))
        timings.append((perf_counter() - start) * 1000)
    print("median answerability model ms", round(median(timings), 1), flush=True)
    report("finetuned-minilm", rows, predictions, args.out)
    (args.out / "training.json").write_text(
        json.dumps(
            {
                "seed": 58,
                "base_model": runtime.model_id,
                "revision": runtime.revision,
                "epoch": best_epoch,
                "training_pairs": len(train),
                "positive_pairs": positives,
                "device": args.device,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
