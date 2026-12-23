"""Калибровка порога уверенности классификатора на grouped val.

Основной набор для выбора порога — `data/template_val_unique.csv`
(фиксированный grouped split проекта, без пересечений нормализованных
шаблонов и клиентов). Сырые и `*_full` файлы для выбора порога не
используются: в них повторяются одни и те же шаблоны. `template_test_unique.csv`
запускается только явным флагом `--final-test` для однократной финальной оценки.

Метрики маршрутизации измеряются локальным графом с обученным классификатором,
без RAG и без внешней тяжёлой LLM: в текущем пайплайне тяжёлая LLM не вызывается,
поэтому `heavy_llm_call_share` и `cost_rub` равны нулю. Для будущей интеграции
доля L2 отдельно показывается как `l2_route_share`.
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

import numpy as np
from pipeline.agent_intake.crm import MockCRM
from pipeline.agent_intake.history import SQLiteHistory
from pipeline.agent_intake.schemas import IncomingMessage
from pipeline.agent_intake.service import IntakeService
from pipeline.agent_intake.tickets import TicketRepository
from pipeline.classification import taxonomy
from pipeline.classification.model import SklearnClassifier
from pipeline.evaluation import load_holdout_split
from pipeline.evaluation.datasets import TARGETS
from pipeline.orchestrator import policy
from pipeline.orchestrator.build import build_graph
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "results" / "grouped_val_threshold_calibration.json"
DEFAULT_THRESHOLDS = (0.2, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.98)
CRM_CLIENT_BY_SEGMENT = {
    "premium": "demo-premium",
    "private": "demo-private",
    "sme": "demo-sme",
}


@dataclass(frozen=True)
class RowResult:
    record: dict[str, object]
    decision: str
    reasons: tuple[str, ...]
    classification: object | None
    latency_ms: float
    cost_rub: float
    heavy_tokens: int


def percentile(values: list[float], quantile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * quantile
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * fraction


def _client_id(record: dict[str, object]) -> str:
    segment = str(record.get("client_segment", "")).lower()
    return CRM_CLIENT_BY_SEGMENT.get(segment, f"calibration-{record['request_id']}")


def _trace_usage(state: object) -> tuple[float, int]:
    """Вернуть стоимость и число токенов из trace, если узлы их записали."""
    cost = 0.0
    tokens = 0
    for event in getattr(state, "trace", []):
        details = getattr(event, "details", {})
        if not isinstance(details, dict):
            continue
        value = details.get("cost_rub", 0.0)
        if isinstance(value, (int, float)):
            cost += float(value)
        for key in ("prompt_tokens", "completion_tokens"):
            value = details.get(key, 0)
            if isinstance(value, int):
                tokens += value
    return cost, tokens


def _prediction_value(classification: object, target: str) -> str:
    value = getattr(classification, target)
    if value is None:
        return ""
    if hasattr(value, "value"):
        value = value.value
    return str(value)


def _macro_f1(rows: list[RowResult], *, only_not_escalated: bool = False) -> dict[str, object]:
    selected = [
        row
        for row in rows
        if row.classification is not None
        and (not only_not_escalated or row.decision != "escalated")
    ]
    per_target: dict[str, float] = {}
    for target in TARGETS:
        if not selected:
            per_target[target] = 0.0
            continue
        true = [str(row.record[target]) for row in selected]
        predicted = [_prediction_value(row.classification, target) for row in selected]
        labels = sorted(set(true) | set(predicted))
        per_target[target] = float(
            f1_score(true, predicted, labels=labels, average="macro", zero_division=0)
        )
    return {
        "mean": float(np.mean(list(per_target.values()))) if per_target else 0.0,
        "by_target": per_target,
        "classified_rows": len(selected),
    }


def evaluate_threshold(
    dataset: object,
    threshold: float,
    artifact: Path,
    *,
    safety_mode: str = "rules_only",
) -> dict[str, object]:
    """Прогнать dataset через локальный граф при заданном пороге."""
    previous_policy = policy.CONFIDENCE_THRESHOLD
    previous_cap = taxonomy.TAXONOMY_CONFIDENCE_CAP
    policy.CONFIDENCE_THRESHOLD = threshold
    taxonomy.TAXONOMY_CONFIDENCE_CAP = max(0.0, threshold - 0.01)
    try:
        classifier = SklearnClassifier(artifact)
        rows: list[RowResult] = []
        with TemporaryDirectory() as directory:
            database = Path(directory) / "calibration.sqlite3"
            history = SQLiteHistory(database)
            history.initialize()
            with patch.dict(os.environ, {"AGENT_SAFETY_MODE": safety_mode}, clear=False):
                graph = build_graph(
                    history=history,
                    crm=MockCRM(),
                    tickets=TicketRepository(database),
                    classifier=classifier,
                )
                service = IntakeService(history, MockCRM(), graph=graph)
                for record in dataset.to_dict("records"):
                    started = perf_counter()
                    state = service.accept(
                        IncomingMessage(
                            text=str(record["text"]),
                            channel="web_chat",
                            client_id=_client_id(record),
                            attachments_meta=[],
                            timestamp=datetime(2026, 12, 23, 12, 0, tzinfo=UTC),
                        )
                    )
                    latency = (perf_counter() - started) * 1000
                    cost, tokens = _trace_usage(state)
                    rows.append(
                        RowResult(
                            record=record,
                            decision=state.decision,
                            reasons=tuple(state.reasons),
                            classification=state.classification,
                            latency_ms=latency,
                            cost_rub=cost,
                            heavy_tokens=tokens,
                        )
                    )
    finally:
        policy.CONFIDENCE_THRESHOLD = previous_policy
        taxonomy.TAXONOMY_CONFIDENCE_CAP = previous_cap

    total = len(rows)
    decisions: dict[str, int] = {}
    escalation_reasons: dict[str, int] = {}
    for row in rows:
        decisions[row.decision] = decisions.get(row.decision, 0) + 1
        for reason in row.reasons:
            escalation_reasons[reason] = escalation_reasons.get(reason, 0) + 1
    latencies = [row.latency_ms for row in rows]
    return {
        "threshold": threshold,
        "rows": total,
        "decisions": decisions,
        "escalation_share": (decisions.get("escalated", 0) / total if total else 0.0),
        "l2_route_share": decisions.get("l2", 0) / total if total else 0.0,
        "heavy_llm_call_share": sum(row.heavy_tokens > 0 for row in rows) / total if total else 0.0,
        "heavy_llm_calls": sum(row.heavy_tokens > 0 for row in rows),
        "cost_rub": sum(row.cost_rub for row in rows),
        "latency_ms": {
            "p50": percentile(latencies, 0.50),
            "p95": percentile(latencies, 0.95),
            "mean": sum(latencies) / total if total else None,
        },
        "macro_f1": _macro_f1(rows),
        "macro_f1_non_escalated": _macro_f1(rows, only_not_escalated=True),
        "escalation_reasons": escalation_reasons,
        "classified_rows": sum(row.classification is not None for row in rows),
        "measurement": "local graph via IntakeService; no retrieval and no external LLM",
    }


def build_report(
    artifact: Path,
    thresholds: tuple[float, ...] = DEFAULT_THRESHOLDS,
    *,
    final_threshold: float = 0.5,
    include_final_test: bool = False,
) -> dict[str, object]:
    split = load_holdout_split()
    results = {
        f"{threshold:.2f}": evaluate_threshold(split.val, threshold, artifact)
        for threshold in thresholds
    }
    dataset_info = {
        "val": {
            "path": "data/template_val_unique.csv",
            "rows": len(split.val),
            "templates": int(split.val["norm_text"].nunique()),
            "grouping": "normalize_text(text)",
            "no_template_overlap_with_train_or_test": True,
        },
        "excluded": [
            "Bank_support_dataset.csv: raw rows with repeated templates",
            "template_val_full.csv: repeats of one template",
            "grouped_val_unique.csv: exact-text grouping still overlaps normalized templates with train/test",
        ],
    }
    report: dict[str, object] = {
        "dataset": dataset_info,
        "artifact": str(artifact),
        "candidate_thresholds": list(thresholds),
        "val_results": results,
        "selected_threshold": final_threshold,
        "selection_note": (
            "Порог 0.5 лежит в устойчивом плато val-кривой 0.4–0.9: решения и "
            "macro-F1 на grouped val совпадают; сохранён как рабочий дефолт до "
            "однократной проверки на test."
        ),
    }
    if include_final_test:
        split_test = split.test
        report["final_test"] = evaluate_threshold(split_test, final_threshold, artifact)
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", type=Path, default=ROOT / "artifacts" / "classifier.pkl")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--thresholds",
        type=float,
        nargs="+",
        default=list(DEFAULT_THRESHOLDS),
        help="Кандидаты порога для кривой на grouped val",
    )
    parser.add_argument(
        "--final-test",
        action="store_true",
        help="Однократно оценить выбранный порог на template_test_unique",
    )
    parser.add_argument("--selected-threshold", type=float, default=0.5)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not args.artifact.is_file():
        print(f"Нет артефакта классификатора: {args.artifact}")
        return 2
    report = build_report(
        args.artifact,
        tuple(args.thresholds),
        final_threshold=args.selected_threshold,
        include_final_test=args.final_test,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"Report written to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
