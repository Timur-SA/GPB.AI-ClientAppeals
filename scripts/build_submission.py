"""Build a reproducible development-profile handover through the real batch API.

No RAG, external LLM or ML-safety weights are used. This is not a production benchmark.
"""

import argparse
import csv
import hashlib
import json
import os
import platform
import socket
import subprocess
import sys
import time
from collections import Counter
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.error import URLError
from urllib.request import urlopen

import pandas as pd
from pipeline.evaluation.datasets import TARGETS
from pipeline.evaluation.text import normalize_text
from scripts.run_dataset_batch import (
    OUTPUT_COLUMNS,
    PROFILE_COLUMNS,
    read_dataset,
    run_batch,
    write_csv,
)
from scripts.run_natural_flow_benchmark import routing_metrics
from sklearn.metrics import precision_recall_fscore_support

ROOT = Path(__file__).resolve().parents[1]
EXPECTED_IDS = frozenset(f"REQ-{number}" for number in range(100001, 102001))
CLASS_COLUMNS = ("slice", "target", "class", "precision", "recall", "f1", "support")
DELIVERY_COLUMNS = ("request_id", "delivery_status", "ticket_status")
TRAIN_FILES = ("template_train_unique.csv", "synthetic_train.csv")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def evaluate(
    dataset: Path, predictions: Path, *, delivery: Path | None = None
) -> tuple[dict, list[dict]]:
    """Keep missing classifications as errors; never silently drop unmatched IDs."""
    source = pd.read_csv(dataset, keep_default_na=False)
    predicted = pd.read_csv(predictions, keep_default_na=False)
    if delivery is not None:
        evidence = pd.read_csv(delivery, keep_default_na=False)
        if set(evidence.columns) != set(DELIVERY_COLUMNS) or set(evidence.request_id) != set(
            predicted.request_id
        ):
            raise ValueError("Delivery evidence must match the prediction IDs")
        predicted = predicted.merge(evidence, on="request_id", validate="one_to_one")
    required_source = {
        "request_id",
        "label_source",
        "text",
        "created_at",
        "resolution_type",
        *TARGETS,
    }
    required_predictions = {"request_id", "decision", "resolution_type", *TARGETS}
    if not required_source.issubset(source.columns) or not required_predictions.issubset(
        predicted.columns
    ):
        raise ValueError("Missing required evaluation columns")
    for frame in (source, predicted):
        if (
            frame.empty
            or frame["request_id"].eq("").any()
            or frame["request_id"].duplicated().any()
        ):
            raise ValueError("Input and predictions require nonempty, unique request IDs")
    if set(source.request_id) != set(predicted.request_id):
        raise ValueError("Input and predictions must have exactly the same request IDs")
    if not set(predicted.decision) <= {"auto", "l2", "escalated", "clarify"}:
        raise ValueError("Unexpected decision in predictions")
    # Never treat fields from the reference dataset as delivery evidence.
    evidence_fields = [
        field for field in ("delivery_status", "ticket_status", "job_status") if field in predicted
    ]
    source = source.drop(
        columns=["delivery_status", "ticket_status", "job_status"], errors="ignore"
    )
    merged = source.merge(
        predicted, on="request_id", suffixes=("_true", "_pred"), validate="one_to_one"
    )
    labeled = merged[
        merged.label_source.eq("human")
        & merged[[f"{target}_true" for target in TARGETS]].ne("").all(axis=1)
    ].copy()
    if labeled.empty:
        raise ValueError("No complete human labels available for evaluation")
    labeled["norm_text"] = labeled.text.map(normalize_text)
    labeled = labeled.sort_values(["created_at", "request_id"], kind="stable")
    unique = labeled.drop_duplicates("norm_text")
    training = pd.concat([pd.read_csv(ROOT / "data" / name) for name in TRAIN_FILES])
    seen = set(training.text.map(normalize_text))
    slices = {
        "human_rows": labeled,
        "unique_text_groups": unique,
        "unseen_text_groups": unique[~unique.norm_text.isin(seen)],
    }
    metrics: dict = {}
    classes: list[dict] = []
    for name, frame in slices.items():
        report: dict = {"rows": len(frame), "classification": {}}
        for target in TARGETS:
            truth = frame[f"{target}_true"]
            guess = frame[f"{target}_pred"]
            labels = sorted((set(truth) | set(guess)) - {""})
            precision, recall, f1, support = precision_recall_fscore_support(
                truth, guess, labels=labels, zero_division=0
            )
            report["classification"][target] = {
                "macro_f1": float(f1.mean()) if labels else None,
                "missing_predictions": int(guess.eq("").sum()),
                "labels": labels,
            }
            classes.extend(
                {
                    "slice": name,
                    "target": target,
                    "class": label,
                    "precision": float(p),
                    "recall": float(r),
                    "f1": float(f),
                    "support": int(s),
                }
                for label, p, r, f, s in zip(labels, precision, recall, f1, support, strict=True)
            )
        reference = frame.rename(
            columns={"priority_true": "priority", "resolution_type_true": "resolution_type"}
        )
        outcomes = frame[["decision", *evidence_fields]].to_dict("records")
        routing = routing_metrics(reference, outcomes)
        if not {"ticket_status", "delivery_status"}.issubset(evidence_fields) or any(
            row["decision"] == "auto"
            and (not row.get("delivery_status") or not row.get("ticket_status"))
            for row in outcomes
        ):
            # Older prediction files did not record delivery. Unknown is not
            # evidence of zero containment or zero false resolutions.
            routing["delivery_evidence"] = "unavailable"
            routing["unconfirmed_or_failed"] = None
            routing["containment"].update(numerator_auto_decisions=None, rate=None)
            routing["false_resolve"].update(
                numerator_false_auto_decisions=None,
                denominator_candidate_auto_decisions=None,
                rate_among_auto_decisions=None,
                rate_of_all_labeled_flow_requests=None,
            )
        else:
            routing["delivery_evidence"] = "complete"
        report["routing"] = routing
        report["routing"]["population"] = name
        metrics[name] = report
    ids = set(source.request_id)
    return {
        "dataset": {
            "rows": len(source),
            "expected_rows": len(EXPECTED_IDS),
            "complete": ids == EXPECTED_IDS,
            "missing_ids": sorted(EXPECTED_IDS - ids),
            "unexpected_ids": sorted(ids - EXPECTED_IDS),
            "sha256": sha256(dataset),
        },
        "predictions": {
            "rows": len(predicted),
            "sha256": sha256(predictions),
            "decisions": dict(Counter(predicted.decision)),
        },
        "method": {
            "labels": "union of reference and nonempty predicted labels per slice and target",
            "missing": "empty predictions remain false negatives; zero_division=0",
            "groups": "first chronological human row per normalize_text group",
            "unseen": "exclude normalized texts in template_train_unique.csv and synthetic_train.csv",
            "scope": "descriptive development run; no RAG, ML-safety, external LLM or production quality claim",
        },
        "slices": metrics,
    }, classes


def build(dataset: Path, output: Path, allow_incomplete: bool) -> None:
    with dataset.open(encoding="utf-8-sig", newline="") as stream:
        count = sum(1 for _ in csv.DictReader(stream))
    rows = read_dataset(dataset, count if allow_incomplete else 2000)
    if not rows:
        raise ValueError("Dataset is empty")
    ids = {row["request_id"] for row in rows}
    if not ids <= EXPECTED_IDS:
        raise ValueError("Dataset has unexpected official request IDs")
    source_commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
    ).strip()
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="gpb-submission-") as temporary:
        work = Path(temporary)
        artifact = work / "classifier.pkl"
        profiles = work / "profiles.csv"
        write_csv(profiles, PROFILE_COLUMNS, rows)
        # Isolate all application settings from the caller's local configuration.
        environment = {
            key: value
            for key, value in os.environ.items()
            if not key.startswith(("AGENT_", "CLASSIFIER_", "LLM_", "OPENROUTER_"))
            and key not in {"REDIS_URL", "L2_DRAFT_PROVIDER"}
        }
        environment.update(
            {
                "AGENT_PROFILE": "development",
                "L2_DRAFT_PROVIDER": "rules",
                "AGENT_SAFETY_MODE": "rules_only",
                "AGENT_DB_PATH": str(work / "agent.sqlite3"),
                "AGENT_BATCH_PROFILE_CSV": str(profiles),
                "CLASSIFIER_ARTIFACT": str(artifact),
                "CLASSIFIER_CONFIDENCE_THRESHOLD": "0.5",
                "PYTHONUTF8": "1",
            }
        )
        subprocess.run(
            [sys.executable, "-m", "scripts.train_classifier", "--out", str(artifact)],
            cwd=ROOT,
            env=environment,
            check=True,
        )
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            port = listener.getsockname()[1]
        base = f"http://127.0.0.1:{port}"
        with (work / "api.log").open("w", encoding="utf-8") as log:
            process = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "uvicorn",
                    "pipeline.agent_intake.main:app",
                    "--host",
                    "127.0.0.1",
                    "--port",
                    str(port),
                ],
                cwd=ROOT,
                env=environment,
                stdout=log,
                stderr=subprocess.STDOUT,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
            )
            try:
                deadline = time.monotonic() + 60
                while True:
                    if process.poll() is not None:
                        raise RuntimeError("Development API exited before readiness")
                    try:
                        with urlopen(f"{base}/readyz", timeout=2) as response:
                            if response.status == 200:
                                break
                    except URLError, TimeoutError:
                        pass
                    if time.monotonic() >= deadline:
                        raise RuntimeError("Development API did not become ready")
                    time.sleep(0.2)
                predictions = output / "predictions.csv"
                delivery = output / "delivery.csv"
                batch_results = list(run_batch(rows, base, 1800))
                write_csv(predictions, OUTPUT_COLUMNS, batch_results)
                write_csv(delivery, DELIVERY_COLUMNS, batch_results)
            finally:
                process.terminate()
                process.wait(timeout=15)
        summary, classes = evaluate(dataset, predictions, delivery=delivery)
        summary.update(
            {
                "schema": "gpb-s4-07-submission-v1",
                "generated_at": datetime.now(UTC).isoformat(),
                "source_commit": source_commit,
                "generator_sha256": sha256(Path(__file__)),
                "training_files_sha256": {
                    name: sha256(ROOT / "data" / name) for name in TRAIN_FILES
                },
                "profile": {
                    "name": "development",
                    "classifier": "sklearn",
                    "safety": "rules_only",
                    "retrieval": False,
                    "grounding": False,
                    "llm": False,
                    "trusted_batch_profiles": True,
                    "classifier_sha256": sha256(artifact),
                },
                "environment": {
                    "python": platform.python_version(),
                    "platform": platform.platform(),
                    "packages": {
                        name: version(name)
                        for name in (
                            "fastapi",
                            "pydantic",
                            "uvicorn",
                            "pandas",
                            "scikit-learn",
                            "numpy",
                        )
                    },
                },
                "files": {
                    "per_class": "per-class.csv",
                    "predictions": "predictions.csv",
                    "delivery": delivery.name,
                    "delivery_sha256": sha256(delivery),
                },
            }
        )
        with (output / "per-class.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=CLASS_COLUMNS)
            writer.writeheader()
            writer.writerows(classes)
        summary["files"]["per_class_sha256"] = sha256(output / "per-class.csv")
        (output / "summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    print(f"Saved {len(rows)} predictions and per-class metrics to {output}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT / "data/Bank_support_dataset.csv")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/submission")
    parser.add_argument(
        "--allow-incomplete", action="store_true", help="Record the missing official IDs explicitly"
    )
    args = parser.parse_args()
    if args.dataset.resolve() in {
        args.output_dir.resolve() / name
        for name in ("predictions.csv", "per-class.csv", "summary.json")
    }:
        parser.error("Dataset must not be overwritten by output files")
    try:
        build(args.dataset, args.output_dir, args.allow_incomplete)
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        print(f"Submission build failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
