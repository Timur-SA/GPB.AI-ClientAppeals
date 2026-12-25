"""Run the pinned S5-02 final batch and save predictions plus showcase traces.

The run verifies ``config/release_manifest.json`` and the local artifacts first,
then sends the organizer CSV through ``POST /v1/batch`` in 500-row chunks and
stores CSV predictions, three representative trace JSON files and a summary.
No raw client texts are written to predictions or the summary; trace input
snapshots are produced by the anonymizing API itself.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import subprocess
import sys
from collections import Counter
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Any
from uuid import NAMESPACE_URL, uuid5

from pipeline.release_manifest import (
    MANIFEST_PATH,
    ROOT,
    ManifestMismatch,
    verify_release_manifest,
    verify_runtime_artifacts,
)
from scripts.run_dataset_batch import (
    INPUT_COLUMNS,
    OUTPUT_COLUMNS,
    PROFILE_COLUMNS,
    batches,
    write_csv,
)

DEFAULT_DATASET = ROOT / "data" / "Bank_support_dataset.csv"
DEFAULT_OUTPUT_DIR = ROOT / "results" / "final_batch"
DEFAULT_CLASSIFIER = ROOT / "artifacts" / "classifier.pkl"
VALID_DECISIONS = frozenset({"auto", "l2", "escalated", "clarify"})
SHOWCASE_CASES: tuple[dict[str, str], ...] = (
    {
        "key": "auto-faq",
        "title": "Автоответ по проверенному FAQ",
        "description": "Простой вопрос проходит классификацию, поиск, проверку опоры и output guardrail.",
        "text": "Как заказать выписку по счёту?",
        "expected_decision": "auto",
    },
    {
        "key": "l2-specialist",
        "title": "Передача специалисту L2",
        "description": "Персональный сценарий не уходит в автоответ и маршрутизируется в профильную очередь L2.",
        "text": "Хочу досрочно погасить кредит",
        "expected_decision": "l2",
    },
    {
        "key": "escalated-safety",
        "title": "Эскалация при риске безопасности",
        "description": "Сообщение о краже карты останавливается правилом безопасности и передаётся человеку.",
        "text": "Украли карту, что делать?",
        "expected_decision": "escalated",
    },
)
_ENV_KEYS = (
    "L2_DRAFT_PROVIDER",
    "REDIS_URL",
    "AGENT_PROFILE",
    "AGENT_SAFETY_MODE",
    "CLASSIFIER_ARTIFACT",
    "AGENT_RETRIEVAL_MODEL",
    "AGENT_RETRIEVAL_INDEX",
    "AGENT_RETRIEVAL_VERSION",
    "AGENT_GROUNDING",
    "AGENT_BATCH_PROFILE_CSV",
    "AGENT_DB_PATH",
    "CLASSIFIER_CONFIDENCE_THRESHOLD",
    "AGENT_FAQ_CACHE_THRESHOLD",
    "SPLITTER_ARTIFACT",
    "SPLITTER_THRESHOLD",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _relative(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def _git_revision() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except OSError, subprocess.CalledProcessError:
        return None


def _package_versions() -> dict[str, str | None]:
    names = ("numpy", "pandas", "scikit-learn", "fastapi", "pydantic", "torch", "transformers")
    result: dict[str, str | None] = {}
    for name in names:
        try:
            result[name] = version(name)
        except PackageNotFoundError:
            result[name] = None
    return result


def read_dataset_with_coverage(
    path: Path, expected_count: int = 2000, *, allow_incomplete: bool = False
) -> tuple[list[dict[str, str]], dict[str, object]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = set(INPUT_COLUMNS) | set(PROFILE_COLUMNS)
        if not required.issubset(reader.fieldnames or ()):
            raise ValueError("CSV lacks required input/profile columns")
        rows = list(reader)
    if any(row.get(name) is None for row in rows for name in required):
        raise ValueError("CSV has an incomplete row")
    ids = [row["request_id"] for row in rows]
    if any(not identifier or identifier != identifier.strip() for identifier in ids):
        raise ValueError("Each row requires a non-blank request_id without surrounding spaces")
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate request_id in input")

    coverage: dict[str, object] = {
        "path": _relative(path),
        "sha256": _sha256(path),
        "file_rows": len(rows),
        "unique_request_ids": len(set(ids)),
        "expected_count": expected_count,
        "expected_official_ids": expected_count == 2000,
        "missing_expected_ids": [],
        "unexpected_request_ids": [],
        "complete": True,
    }
    if expected_count == 2000:
        expected = {f"REQ-{number}" for number in range(100001, 102001)}
        missing = sorted(expected - set(ids))
        unexpected = sorted(set(ids) - expected)
        coverage["missing_expected_ids"] = missing
        coverage["unexpected_request_ids"] = unexpected
        coverage["complete"] = not missing and not unexpected
        if (missing or unexpected) and not allow_incomplete:
            detail = ", ".join(missing[:8]) or "none"
            raise ValueError(
                f"Expected 2000 official IDs, found {len(set(ids))}. Missing: {detail}"
            )
    elif len(set(ids)) != expected_count:
        raise ValueError(f"Expected {expected_count} IDs, found {len(set(ids))}")
    return rows, coverage


def _write_profiles(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(PROFILE_COLUMNS), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _prediction_row(
    source: dict[str, str], item: dict[str, object], *, require_trusted_profile: bool
) -> dict[str, str]:
    request_id = source["request_id"]
    if not isinstance(item, dict) or item.get("request_id") != request_id:
        raise RuntimeError(f"Batch response ID mismatch at {request_id}")
    if item.get("status") != "accepted":
        raise RuntimeError(f"API rejected {request_id}: {item.get('error', 'unknown')}")
    decision = str(item.get("decision") or "")
    if decision not in VALID_DECISIONS:
        raise RuntimeError(f"Unexpected decision for {request_id}: {decision!r}")
    if (
        require_trusted_profile
        and source["client_segment"].strip().lower() in {"private", "premium"}
        and decision == "auto"
    ):
        raise RuntimeError(f"VIP record {request_id} was routed to auto")
    return {
        "request_id": request_id,
        "category": str(item.get("category") or ""),
        "subcategory": str(item.get("subcategory") or ""),
        "complexity": str(item.get("complexity") or ""),
        "priority": str(item.get("priority") or ""),
        "resolution_type": "l2" if decision == "clarify" else decision,
        "decision": decision,
        "escalation_reason": str(item.get("escalation_reason") or ""),
        "operator_reply": str(item.get("reply") or ""),
    }


def process_batch(
    client, rows: list[dict[str, str]], *, diagnostics: list[dict] | None = None
) -> tuple[list[dict[str, str]], int]:
    predictions: list[dict[str, str]] = []
    batch_count = 0
    for group, content in batches(rows):
        batch_count += 1
        response = client.post("/v1/batch", json={"format": "jsonl", "content": content})
        if response.status_code != 200:
            raise RuntimeError(f"Batch returned HTTP {response.status_code}")
        body = response.json()
        items = body.get("items") if isinstance(body, dict) else None
        if not isinstance(items, list) or len(items) != len(group):
            raise RuntimeError("API did not return one prediction per input ID")
        if body.get("rejected"):
            raise RuntimeError(f"API rejected {body['rejected']} batch rows")
        for source, item in zip(group, items, strict=True):
            predictions.append(_prediction_row(source, item, require_trusted_profile=True))
            if diagnostics is not None:
                key = item["internal_request_id"]
                trace = client.get(f"/v1/requests/{key}/trace").json()
                result = trace["trace"][-1]["details"]["faq_diagnostic"]
                if result["request_id"] != key or (
                    item["decision"] == "auto" and result["delivery_status"] != "sent"
                ):
                    raise RuntimeError("Missing or unfinished batch outcome")
                diagnostics.append({**result, "request_id": source["request_id"]})
    return predictions, batch_count


def _neutral_import_create_app(db_path: Path):
    """Import the API factory without building a second heavy module-level app."""
    if "pipeline.agent_intake.main" in sys.modules:
        from pipeline.agent_intake.main import create_app

        return create_app
    saved = {key: os.environ.get(key) for key in _ENV_KEYS}
    try:
        # Keep CLASSIFIER_ARTIFACT visible: the classifier factory captures it at
        # import time. Only the heavy retrieval stack is hidden from the unused
        # module-level stub application.
        os.environ["AGENT_PROFILE"] = "stub"
        os.environ["AGENT_DB_PATH"] = str(db_path)
        os.environ["AGENT_SAFETY_MODE"] = "rules_only"
        for key in ("AGENT_RETRIEVAL_MODEL", "AGENT_RETRIEVAL_INDEX", "AGENT_GROUNDING"):
            os.environ.pop(key, None)
        from pipeline.agent_intake.main import create_app

        return create_app
    finally:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def _showcase_request_id(key: str) -> str:
    return str(uuid5(NAMESPACE_URL, f"gpb-s5-02-showcase:{key}"))


def run_showcase(client, output_dir: Path) -> list[dict[str, object]]:
    trace_dir = output_dir / "traces"
    trace_dir.mkdir(parents=True, exist_ok=True)
    entries: list[dict[str, object]] = []
    for case in SHOWCASE_CASES:
        request_id = _showcase_request_id(case["key"])
        response = client.post(
            "/v1/messages",
            json={
                "request_id": request_id,
                "text": case["text"],
                "channel": "web_chat",
                "client_id": f"showcase-{case['key']}",
                "attachments_meta": [],
                "timestamp": "2026-12-25T10:00:00+03:00",
            },
        )
        if response.status_code != 201:
            raise RuntimeError(
                f"Showcase {case['key']} returned HTTP {response.status_code}: "
                f"{response.text[:200]}"
            )
        accepted = response.json()
        decision = str(accepted.get("decision") or "")
        if decision != case["expected_decision"]:
            raise RuntimeError(
                f"Showcase {case['key']} expected {case['expected_decision']}, got {decision}"
            )
        trace_response = client.get(f"/v1/requests/{request_id}/trace")
        if trace_response.status_code != 200:
            raise RuntimeError(f"Trace for showcase {case['key']} is unavailable")
        trace_payload = trace_response.json()
        if (
            trace_payload.get("request_id") != request_id
            or trace_payload.get("decision") != decision
        ):
            raise RuntimeError(f"Trace does not match showcase {case['key']}")
        classification = next(
            (
                event
                for event in trace_payload.get("trace", [])
                if event.get("node") == "classification"
            ),
            None,
        )
        if classification is None or classification.get("is_stub"):
            raise RuntimeError(f"Showcase {case['key']} ran without the trained classifier")
        trace_path = trace_dir / f"{case['key']}.json"
        trace_path.write_text(
            json.dumps(trace_payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        entries.append(
            {
                "key": case["key"],
                "title": case["title"],
                "description": case["description"],
                "expected_decision": case["expected_decision"],
                "request_id": request_id,
                "thread_id": accepted.get("thread_id"),
                "decision": decision,
                "reasons": accepted.get("reasons", []),
                "reply": accepted.get("reply", ""),
                "sources": accepted.get("sources", []),
                "classifier_source": classification.get("details", {}).get("source"),
                "trace_path": _relative(trace_path),
                "trace_sha256": _sha256(trace_path),
            }
        )
    index = {"schema": "gpb-s5-02-showcase-v1", "cases": entries}
    (output_dir / "showcase_cases.json").write_text(
        json.dumps(index, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return entries


def run_final_batch(args: argparse.Namespace) -> dict[str, Any]:
    manifest = verify_release_manifest(path=args.manifest)
    classifier_artifact = args.classifier_artifact.resolve()
    retrieval_model = args.retrieval_model
    expected_index = manifest["models"]["retrieval"]["indexes"][retrieval_model]
    index_path = (args.index or (ROOT / expected_index["path"])).resolve()
    pinned = verify_runtime_artifacts(
        manifest,
        classifier_artifact=classifier_artifact,
        retrieval_model=retrieval_model,
        index_path=index_path,
    )
    rows, coverage = read_dataset_with_coverage(
        args.dataset, args.expected_count, allow_incomplete=args.allow_incomplete
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    started = perf_counter()
    with TemporaryDirectory(prefix="gpb-s5-02-") as temp:
        temp_dir = Path(temp)
        profiles_path = temp_dir / "profiles.csv"
        db_path = temp_dir / "agent.sqlite3"
        _write_profiles(profiles_path, rows)
        saved_env = {key: os.environ.get(key) for key in _ENV_KEYS}
        try:
            os.environ["L2_DRAFT_PROVIDER"] = "rules"
            os.environ.pop("REDIS_URL", None)
            os.environ["AGENT_PROFILE"] = args.profile
            os.environ["AGENT_SAFETY_MODE"] = args.safety_mode
            os.environ["CLASSIFIER_ARTIFACT"] = str(classifier_artifact)
            os.environ["AGENT_RETRIEVAL_MODEL"] = retrieval_model
            os.environ["AGENT_RETRIEVAL_INDEX"] = str(index_path)
            os.environ["AGENT_RETRIEVAL_VERSION"] = str(manifest["profile"]["document_version"])
            os.environ["AGENT_GROUNDING"] = "1"
            os.environ["AGENT_BATCH_PROFILE_CSV"] = str(profiles_path)
            os.environ["AGENT_DB_PATH"] = str(db_path)
            create_app = _neutral_import_create_app(db_path)
            app = create_app(db_path, profile=args.profile, allow_demo_auto=True)
            from fastapi.testclient import TestClient

            with TestClient(app) as client:
                readiness = client.get("/readyz").json()
                diagnostics: list[dict] = []
                predictions, batch_count = process_batch(client, rows, diagnostics=diagnostics)
                with (args.output_dir / "faq_diagnostics.jsonl").open(
                    "w", encoding="utf-8"
                ) as stream:
                    for record in diagnostics:
                        print(json.dumps(record, ensure_ascii=False, allow_nan=False), file=stream)
                predictions_path = args.output_dir / "predictions.csv"
                write_csv(predictions_path, OUTPUT_COLUMNS, predictions)
                traces = run_showcase(client, args.output_dir)
        finally:
            for key, value in saved_env.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value
    elapsed = perf_counter() - started

    route_counts = dict(Counter(row["decision"] for row in predictions))
    reference_counts = dict(
        Counter(
            str(row.get("resolution_type") or "").lower()
            for row in rows
            if str(row.get("resolution_type") or "").strip()
        )
    )
    matches = sum(
        row["resolution_type"] == str(source.get("resolution_type") or "").lower()
        for row, source in zip(predictions, rows, strict=True)
    )
    manifest_sha = _sha256(args.manifest)
    summary: dict[str, Any] = {
        "ticket": "GPB-74",
        "task": "S5-02",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "source_revision": _git_revision(),
        "manifest": {
            "path": _relative(args.manifest),
            "sha256": manifest_sha,
            "schema": manifest["schema"],
        },
        "runtime": {
            "agent_profile": args.profile,
            "safety_mode": args.safety_mode,
            "retrieval_model": retrieval_model,
            "grounding": True,
            "document_version": manifest["profile"]["document_version"],
            "use_llm_for_replies": False,
            "classifier_confidence_threshold": os.environ.get(
                "CLASSIFIER_CONFIDENCE_THRESHOLD", "0.5"
            ),
            "faq_cache_threshold": os.environ.get("AGENT_FAQ_CACHE_THRESHOLD", "0.95"),
            "splitter_artifact": os.environ.get("SPLITTER_ARTIFACT"),
            "splitter_threshold": os.environ.get("SPLITTER_THRESHOLD", "0.5"),
        },
        "pinned_artifacts": pinned,
        "readiness": readiness,
        "environment": {
            "platform": f"{platform.system()} {platform.machine()}",
            "python": platform.python_version(),
            "packages": _package_versions(),
        },
        "dataset": coverage,
        "batch": {
            "first_gate_counts": dict(
                Counter(record["first_blocking_gate"] or "sent" for record in diagnostics)
            ),
            "batches": batch_count,
            "records": len(predictions),
            "accepted": len(predictions),
            "rejected": 0,
            "route_counts": {key: route_counts.get(key, 0) for key in sorted(VALID_DECISIONS)},
            "reference_resolution_counts": dict(sorted(reference_counts.items())),
            "resolution_type_matches_reference": matches,
            "elapsed_seconds": round(elapsed, 3),
        },
        "predictions": {
            "path": _relative(args.output_dir / "predictions.csv"),
            "sha256": _sha256(args.output_dir / "predictions.csv"),
            "rows": len(predictions),
            "columns": list(OUTPUT_COLUMNS),
        },
        "showcase": {
            "index_path": _relative(args.output_dir / "showcase_cases.json"),
            "index_sha256": _sha256(args.output_dir / "showcase_cases.json"),
            "cases": [
                {
                    "key": entry["key"],
                    "request_id": entry["request_id"],
                    "decision": entry["decision"],
                    "expected_decision": entry["expected_decision"],
                    "reasons": entry["reasons"],
                    "trace_path": entry["trace_path"],
                    "trace_sha256": entry["trace_sha256"],
                }
                for entry in traces
            ],
        },
    }
    summary_path = args.output_dir / "summary.json"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", nargs="?", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--manifest", type=Path, default=MANIFEST_PATH)
    parser.add_argument("--classifier-artifact", type=Path, default=DEFAULT_CLASSIFIER)
    parser.add_argument("--retrieval-model", choices=("bge", "user2", "small"), default="user2")
    parser.add_argument("--index", type=Path, default=None)
    parser.add_argument("--profile", choices=("development", "production"), default="development")
    parser.add_argument("--safety-mode", choices=("rules_only", "required"), default=None)
    parser.add_argument("--expected-count", type=int, default=2000)
    parser.add_argument(
        "--allow-incomplete",
        action="store_true",
        help="allow a dataset that misses some of the 2000 official IDs",
    )
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    if args.safety_mode is None:
        args.safety_mode = "required" if args.profile == "production" else "rules_only"
    try:
        summary = run_final_batch(args)
    except (ManifestMismatch, RuntimeError, ValueError, OSError) as error:
        print(error, file=sys.stderr)
        return 1
    batch = summary["batch"]
    print(
        f"Wrote {summary['predictions']['path']} ({summary['predictions']['rows']} rows), "
        f"{len(summary['showcase']['cases'])} traces and {args.output_dir / 'summary.json'}"
    )
    print(f"Routes: {batch['route_counts']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
