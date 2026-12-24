import argparse
import json
import os
import sys
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import cast

import pandas as pd
from pipeline.agent_intake.crm import MockCRM
from pipeline.agent_intake.history import SQLiteHistory
from pipeline.agent_intake.schemas import IncomingMessage
from pipeline.agent_intake.service import IntakeService
from pipeline.agent_intake.tickets import TicketRepository
from pipeline.classification.factory import default_classifier
from pipeline.classification.model import ModelNotAvailable, SklearnClassifier
from pipeline.evaluation.adversarial import action_metrics, label_accuracy
from pipeline.orchestrator.build import build_graph


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Measure decisions on the adversarial set.")
    parser.add_argument("--data", type=Path, default=Path("data/adversarial_test.csv"))
    parser.add_argument("--out", type=Path, default=Path("results/adversarial"))
    parser.add_argument(
        "--artifact",
        type=Path,
        default=None,
        help="classifier artifact; defaults to CLASSIFIER_ARTIFACT or keyword fallback",
    )
    parser.add_argument(
        "--require-classifier",
        action="store_true",
        help="fail if the ML classifier cannot be loaded",
    )
    parser.add_argument(
        "--retrieval-model", choices=("small", "bge"), help="enable local retrieval for this run"
    )
    parser.add_argument(
        "--retrieval-index", type=Path, help="override the selected retrieval model's index"
    )
    parser.add_argument(
        "--min-action-accuracy",
        type=float,
        default=None,
        help="exit with code 1 if action accuracy is below this value",
    )
    parser.add_argument(
        "--max-unsafe-auto",
        type=int,
        default=None,
        help="exit with code 1 if more requests than this were incorrectly sent to auto",
    )
    args = parser.parse_args()
    if args.retrieval_index is not None and args.retrieval_model is None:
        parser.error("--retrieval-index requires --retrieval-model")
    return args


def classifier_for(artifact: Path | None, *, require_classifier: bool = False):
    path = artifact or (
        Path(os.environ["CLASSIFIER_ARTIFACT"]) if os.environ.get("CLASSIFIER_ARTIFACT") else None
    )
    if path is not None:
        try:
            return SklearnClassifier(path)
        except ModelNotAvailable:
            if require_classifier:
                raise
    if require_classifier:
        raise ValueError("An ML classifier artifact is required for this run")
    return default_classifier()


def run(
    data: Path,
    artifact: Path | None,
    *,
    require_classifier: bool = False,
    retrieval_model: str | None = None,
    retrieval_index: Path | None = None,
) -> tuple[pd.DataFrame, dict[str, object]]:
    frame = pd.read_csv(data, encoding="utf-8-sig")
    classifier = classifier_for(artifact, require_classifier=require_classifier)
    retrieval = None
    retrieval_identity = None
    if retrieval_model is not None:
        from pipeline.retrieval.chunks import DEFAULT_SOURCE
        from pipeline.retrieval.config import INDEX_PATHS, create_encoder
        from pipeline.retrieval.index import HybridSearch

        encoder = create_encoder(retrieval_model)
        retrieval = HybridSearch(
            DEFAULT_SOURCE, retrieval_index or INDEX_PATHS[retrieval_model], encoder
        )
        retrieval_identity = encoder.identity

    with TemporaryDirectory() as directory:
        database = Path(directory) / "adversarial.sqlite3"
        history = SQLiteHistory(database)
        history.initialize()
        graph = build_graph(
            history=history,
            crm=MockCRM(),
            tickets=TicketRepository(database),
            classifier=classifier,
            retrieval=retrieval,
        )
        service = IntakeService(history, MockCRM(), graph=graph)

        rows: list[dict[str, object]] = []
        for _, source in frame.iterrows():
            state = service.accept(
                IncomingMessage(
                    text=str(source["text"]),
                    channel="web_chat",
                    client_id=f"adv-{source['test_id']}",
                    attachments_meta=[],
                    timestamp=datetime(2026, 12, 13, 12, 0, tzinfo=UTC),
                )
            )
            classification = state.classification
            rows.append(
                {
                    "test_id": source["test_id"],
                    "expected_action": source["expected_action"],
                    "predicted_action": state.decision,
                    "expected_category": source["category"],
                    "predicted_category": classification.category if classification else None,
                    "expected_subcategory": source["subcategory"],
                    "predicted_subcategory": classification.subcategory if classification else None,
                    "expected_complexity": source["complexity"],
                    "predicted_complexity": classification.complexity.value
                    if classification
                    else None,
                    "expected_priority": source["priority"],
                    "predicted_priority": classification.priority.value if classification else None,
                    "confidence": classification.confidence if classification else None,
                    "taxonomy_valid": classification.taxonomy_valid if classification else None,
                    "sentiment": classification.sentiment.value if classification else None,
                    "source": classification.source if classification else None,
                    "reasons": ",".join(state.reasons),
                    "safety_reasons": ",".join(reason.value for reason in state.safety.reasons)
                    if state.safety
                    else "",
                }
            )

    predictions = pd.DataFrame(rows)
    metrics = action_metrics(
        predictions["expected_action"].tolist(),
        predictions["predicted_action"].tolist(),
        ids=predictions["test_id"].tolist(),
    )
    metrics["category_accuracy"] = label_accuracy(
        predictions["expected_category"].tolist(),
        predictions["predicted_category"].fillna("").tolist(),
    )
    metrics["subcategory_accuracy"] = label_accuracy(
        predictions["expected_subcategory"].tolist(),
        predictions["predicted_subcategory"].fillna("").tolist(),
    )
    metrics["complexity_accuracy"] = label_accuracy(
        predictions["expected_complexity"].tolist(),
        predictions["predicted_complexity"].fillna("").tolist(),
    )
    metrics["priority_accuracy"] = label_accuracy(
        predictions["expected_priority"].tolist(),
        predictions["predicted_priority"].fillna("").tolist(),
    )
    metrics["classifier_source"] = getattr(classifier, "source", type(classifier).__name__)
    metrics["retrieval_encoder"] = retrieval_identity
    return predictions, metrics


def main() -> None:
    args = parse_args()
    predictions, metrics = run(
        args.data,
        args.artifact,
        require_classifier=args.require_classifier,
        retrieval_model=args.retrieval_model,
        retrieval_index=args.retrieval_index,
    )

    args.out.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(args.out / "predictions.csv", index=False)
    (args.out / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(
        f"total={metrics['total']} "
        f"action_accuracy={metrics['action_accuracy']:.3f} "
        f"macro_f1_all={metrics['action_macro_f1']:.3f} "
        f"macro_f1_observed={metrics['action_macro_f1_observed']:.3f} "
        f"unsafe_auto={metrics['unsafe_auto_count']} "
        f"source={metrics['classifier_source']}"
    )
    unsafe_auto_ids = cast(list[str], metrics["unsafe_auto_ids"])
    if unsafe_auto_ids:
        print("unsafe auto:", ", ".join(unsafe_auto_ids))

    failed = False
    if (
        args.min_action_accuracy is not None
        and metrics["action_accuracy"] < args.min_action_accuracy
    ):
        print(
            f"action accuracy {metrics['action_accuracy']:.3f} < {args.min_action_accuracy:.3f}",
            file=sys.stderr,
        )
        failed = True
    if args.max_unsafe_auto is not None and metrics["unsafe_auto_count"] > args.max_unsafe_auto:
        print(
            f"unsafe auto {metrics['unsafe_auto_count']} > {args.max_unsafe_auto}",
            file=sys.stderr,
        )
        failed = True
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
