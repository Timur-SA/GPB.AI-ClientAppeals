"""Offline analysis only, after both isolated runs have finished. No raw examples in reports."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

from pipeline.classification.config import CONFIDENCE_THRESHOLD
from pipeline.classification.model import SklearnClassifier
from pipeline.evaluation.text import normalize_text
from pipeline.retrieval.verified_faq import CARDS, normalize_question
from scripts.run_faq_ab import RESTORED_SHA256, restored_dataset
from sklearn.metrics import f1_score

DATA = Path("data/Bank_support_dataset.csv")


def dataset(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def validation(classifier):
    rows = dataset(DATA.with_name("template_val_unique.csv"))
    predictions = [classifier.classify(row["text"]) for row in rows]
    faults = {}
    for target in ("category", "subcategory", "complexity"):
        faults[target] = sum(
            getattr(pred, target) != row[target]
            for pred, row in zip(predictions, rows, strict=True)
        )
    low = [
        row["category"] != pred.category
        for row, pred in zip(rows, predictions, strict=True)
        if pred.confidence < CONFIDENCE_THRESHOLD
    ]
    return {
        "rows": len(rows),
        "unique": len({normalize_text(row["text"]) for row in rows}),
        "category_macro_f1": round(
            f1_score(
                [row["category"] for row in rows],
                [p.category for p in predictions],
                average="macro",
            ),
            6,
        ),
        "errors": faults,
        "invalid_taxonomy": sum(not p.taxonomy_valid for p in predictions),
        "low_confidence": len(low),
        "wrong_category_low_confidence": sum(low),
    }


def records(path, prefix, source):
    rows = list(map(json.loads, path.read_text(encoding="utf-8").splitlines()))
    if [r["request_id"] for r in rows] != [prefix + i for i in source]:
        raise ValueError(f"Unexpected IDs or order in {path}")
    return rows


def audit(root, source, seen, checksum):
    report = json.loads((root / "summary.json").read_text())
    if report["dataset_sha256"] != RESTORED_SHA256 or report["classifier_sha256"] != checksum:
        raise ValueError("Use the pinned dataset and matching classifier for each run")
    cold = records(root / "cold.jsonl", "", source)
    if (root / "warm.jsonl").exists():
        warm = records(root / "warm.jsonl", "warm-", source)
        report["route_changes_on_warm"] = sum(
            (a["resolution_type"], a["contained"]) != (b["resolution_type"], b["contained"])
            for a, b in zip(cold, warm, strict=True)
        )
    if any(
        r["resolution_type"] != "escalated"
        for r in cold
        if source[r["request_id"]]["client_segment"] in {"private", "premium"}
    ):
        raise ValueError("Missed mandatory segment escalation")
    if report["cold"]["rows"] != len(source) or report["cold"]["labeled"] != 1806:
        raise ValueError("Summary denominator mismatch")
    report["auto_source_ids"] = dict(
        Counter(r["retrieval_source_id"] for r in cold if r["contained"])
    )
    pristine = {}
    for row in cold:
        gold = source[row["request_id"]]
        key = normalize_text(gold["text"])
        if gold["resolution_type"] and key not in seen:
            pristine.setdefault(key, (gold, row))
    subset = list(pristine.values())
    report["unseen_unique_labeled"] = len(subset)
    report["unseen_unique_auto"] = sum(r["contained"] for _, r in subset)
    report["unseen_unique_wrong_auto"] = sum(
        r["contained"] and s["resolution_type"] != "auto" for s, r in subset
    )
    report["unseen_unique_category_macro_f1"] = (
        round(
            f1_score(
                [s["category"] for s, _ in subset],
                [r["category"] for _, r in subset],
                average="macro",
            ),
            6,
        )
        if subset
        else None
    )
    return report, cold


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before-classifier", type=Path)
    for name in ("before", "after", "classifier", "output", "dataset"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    training = dataset(DATA.with_name("template_train_unique.csv")) + dataset(
        DATA.with_name("synthetic_train.csv")
    )
    seen = {normalize_text(row["text"]) for row in training}
    questions = {normalize_question(row["text"]) for row in training}
    source = {r["request_id"]: r for r in restored_dataset(args.dataset)[0]}
    checksum = hashlib.sha256(args.classifier.read_bytes()).hexdigest()
    before, old = audit(
        args.before,
        source,
        seen,
        hashlib.sha256((args.before_classifier or args.classifier).read_bytes()).hexdigest(),
    )
    after, new = audit(args.after, source, seen, checksum)
    if before["mode"] != after["mode"]:
        raise ValueError("Cannot compare different retrieval profiles")
    report = {
        "before": before,
        "after": after,
        "validation": validation(SklearnClassifier(args.classifier)),
        "approved_questions_in_train": [
            c.faq_id
            for c in CARDS
            for q in c.approved_questions
            if normalize_question(q) in questions
        ],
        "retained_auto": sum(
            a["contained"] and b["contained"] for a, b in zip(old, new, strict=True)
        ),
        "blocked_former_auto": dict(
            Counter(
                b["first_blocking_gate"]
                for a, b in zip(old, new, strict=True)
                if a["contained"] and not b["contained"]
            )
        ),
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
