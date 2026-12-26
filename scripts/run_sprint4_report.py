"""Measure the pinned Sprint 4 API profile against the GPB-49 LinearSVC baseline."""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import subprocess
from collections import Counter
from datetime import UTC, datetime
from hashlib import file_digest
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from time import process_time
from unittest.mock import patch
from urllib.parse import urlsplit

from exp.classification_baseline import build_pipeline, build_train
from pipeline.evaluation import TARGETS, load_holdout_split, load_synthetic_train
from pipeline.evaluation.datasets import (
    HOLDOUT_TEST,
    HOLDOUT_TRAIN,
    HOLDOUT_VAL,
    ORIGINAL_RAW,
    SYNTHETIC_TRAIN,
)
from scripts.run_natural_flow_benchmark import (
    CANDIDATE_DECISIONS,
    DECISIONS,
    ROOT,
    build_report,
    call_candidate,
    latency_summary,
    load_natural_flow,
    routing_metrics,
)
from sklearn.metrics import precision_recall_fscore_support


def compare_quality(flow, results, split, synthetic):
    unique = flow.drop_duplicates("norm_text").set_index("norm_text")
    first = {result["norm_text"]: result for result in reversed(results)}
    training_groups = set(split.train["norm_text"]) | set(synthetic["norm_text"])
    unseen = flow.loc[~flow["norm_text"].isin(training_groups)]
    cohorts = {"unique": flow, "unseen": unseen, "test": split.test, "validation": split.val}
    baselines = {}
    for target in TARGETS:
        training = build_train("both", split.train, synthetic, target=target)
        baselines[target] = build_pipeline("svc", seed=42).fit(
            training["norm_text"], training[target]
        )
    quality = {}
    for name, reference in cohorts.items():
        groups = list(dict.fromkeys(reference["norm_text"]))
        if (name != "unique" and set(groups) & training_groups) or set(groups) - set(unique.index):
            raise ValueError(f"{name} overlaps training or is absent from the source flow")
        if any(
            reference[target].ne(reference["norm_text"].map(unique[target])).any()
            for target in TARGETS
        ):
            raise ValueError(f"{name} labels differ from the source flow")
        scored = [group for group in groups if first[group]["classification_ran"]]
        quality[name] = {
            "file_rows": len(reference),
            "groups_total": len(groups),
            "groups_scored": len(scored),
            "groups_stopped_by_safety": sum(first[group]["safety_blocked"] for group in groups),
            "targets": {},
        }
        for target in TARGETS:
            baseline = baselines[target]
            scores = {"baseline_macro_f1": None, "candidate_macro_f1": None, "delta_macro_f1": None}
            classes = []
            expected = unique.loc[groups, target].value_counts()
            actual = unique.loc[scored, target]
            candidate = [first[group]["classification"].get(target) for group in scored]
            base = baseline.predict(scored).tolist() if scored else []
            labels = sorted(
                set(expected.index) | set(base) | {label for label in candidate if label}
            )
            for label in labels:
                support = int(expected.get(label, 0))
                classes.append(
                    {
                        "label": label,
                        "groups_total": support,
                        "groups_scored": int(actual.eq(label).sum()),
                        "rare": 0 < support <= 5,
                    }
                )
            if scored:
                for side, predicted in (("baseline", base), ("candidate", candidate)):
                    precision, recall, f1, _ = precision_recall_fscore_support(
                        actual,
                        [label or "__missing_prediction__" for label in predicted],
                        labels=labels,
                        average=None,
                        zero_division=0,
                    )
                    for row, p, r, f in zip(classes, precision, recall, f1, strict=True):
                        row.update({f"{side}_precision": p, f"{side}_recall": r, f"{side}_f1": f})
                    scores[f"{side}_macro_f1"] = float(f1.mean())
                scores["delta_macro_f1"] = (
                    scores["candidate_macro_f1"] - scores["baseline_macro_f1"]
                )
            quality[name]["targets"][target] = scores | {"classes": classes}
    quality["training_overlap_flow_groups"] = len(set(unique.index) & training_groups)
    return quality


def summarize(flow, results, elapsed_cpu):
    unique_mask = ~flow["norm_text"].duplicated()
    unique = [result for result, keep in zip(results, unique_mask, strict=True) if keep]
    result = build_report(flow, results, cost_per_call=0, candidate_url="local ASGI")
    del result["classification_macro_f1"], result["cache_effect"], result["cost"]
    result["latency"]["measurement"] = "Sequential ASGI; POST and POST+trace; no network or warmup"
    result["latency"]["post_unique"] = latency_summary([row["post_latency_ms"] for row in unique])
    result["latency"]["post_full"] = latency_summary([row["post_latency_ms"] for row in results])
    result["routing_unique"] = routing_metrics(flow.loc[unique_mask], unique)
    result["routing_unique"]["population"] = "first chronological request per normalized text group"
    result["route_counts"] = {
        "unique": dict(Counter(row["decision"] for row in unique)),
        "full": dict(Counter(row["decision"] for row in results)),
    }
    result["faq_cache_hits"] = {
        "unique": dict(Counter(row["cache_layer"] for row in unique if row["cache_layer"])),
        "full": dict(Counter(row["cache_layer"] for row in results if row["cache_layer"])),
    }
    result["faq_cache_effect"] = {
        "requests": len(results),
        "exact_hits_skipping_search": result["faq_cache_hits"]["full"].get("exact", 0),
        "semantic_hits_skipping_rerank_and_answerability": result["faq_cache_hits"]["full"].get(
            "semantic", 0
        ),
    }
    result["cost"] = {
        "external_api_basis": "Local sklearn/torch and deterministic FAQ; no external model provider",
        "host_cost_rub": None,
        "full_loop_process_cpu_seconds": elapsed_cpu,
    }
    result["by_route"] = {}
    for key, rows in (("unique", unique), ("full", results)):
        auto = [row for row in rows if row["decision"] == "auto"]
        if any(
            not row["resolution"].get("reply_sent") or not row["resolution"].get("reply_verified")
            for row in auto
        ):
            raise ValueError("An auto decision has no verified delivery in the trace")
        details = [row["resolution"] for row in rows if "cost_rub" in row["resolution"]]
        observed_cost = sum(float(item["cost_rub"]) for item in details)
        prompt_tokens = sum(item.get("prompt_tokens", 0) for item in details)
        completion_tokens = sum(item.get("completion_tokens", 0) for item in details)
        if observed_cost or prompt_tokens or completion_tokens:
            raise ValueError("External usage appeared in a profile configured for local inference")
        result["cost"][key] = {
            "requests": len(rows),
            "classifier_calls": sum(row["classification_invoked"] for row in rows),
            "verified_auto_replies": len(auto),
            "process_cpu_seconds": sum(row["cpu_seconds"] for row in rows),
            "external_inference_cost_rub": 0.0,
            "external_inference_cost_per_request_rub": 0.0,
            "trace_cost_coverage": len(details),
            "trace_cost_observed_rub": observed_cost,
            "trace_prompt_tokens": prompt_tokens,
            "trace_completion_tokens": completion_tokens,
        }
        routes = {}
        for route in sorted(CANDIDATE_DECISIONS):
            requests = [row for row in rows if row["decision"] == route]
            n = len(requests)
            measured = [row["resolution"] for row in requests if "cost_rub" in row["resolution"]]
            total = sum(float(item["cost_rub"]) for item in measured)
            post = latency_summary([row["post_latency_ms"] for row in requests])
            routes[route] = {
                "requests": n,
                "trace_cost_coverage": len(measured),
                "prompt_tokens": sum(item.get("prompt_tokens", 0) for item in measured),
                "completion_tokens": sum(item.get("completion_tokens", 0) for item in measured),
                "trace_cost_rub": total if n and len(measured) == n else None,
                "trace_cost_per_request_rub": total / n if n and len(measured) == n else None,
                "post_latency": post,
                "local_first_reply_latency": post if route == "auto" else None,
            }
        result["by_route"][key] = routes
    return result


def run_flow(flow):
    from fastapi.testclient import TestClient

    def read(response):
        response.raise_for_status()
        return response.json()

    with (
        TemporaryDirectory(prefix="sprint4-benchmark-") as temp,
        patch.dict(os.environ, {"L2_DRAFT_PROVIDER": "rules", "REDIS_URL": ""}),
    ):
        os.environ["AGENT_DB_PATH"] = str(Path(temp) / "agent.sqlite3")
        from pipeline.agent_intake.main import app

        with TestClient(app) as client:
            readiness = read(client.get("/readyz"))

            def post(url, payload, _token):
                return read(client.post(urlsplit(url).path, json=payload))

            def get(url, _token):
                return read(client.get(urlsplit(url).path))

            started = process_time()
            results = []
            for i, row in enumerate(flow.to_dict("records"), 1):
                started_request = process_time()
                result = call_candidate("http://testserver", row, None, post=post, get=get)
                result["cpu_seconds"] = process_time() - started_request
                if result["classifier_is_stub"]:
                    raise ValueError("Benchmark requires a trained candidate classifier")
                results.append(result)
                if i % 100 == 0 or i == len(flow):
                    print(f"[{i}/{len(flow)}] measured", flush=True)
            elapsed = process_time() - started
            read(client.get("/readyz"))
    return results, elapsed, readiness


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def dataset_coverage(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    expected_ids = {f"REQ-{i:06}" for i in range(100001, 102001)}
    ids = {row["request_id"] for row in rows}
    return {
        "file_rows": len(rows),
        "unique_request_ids": len(ids),
        "human_rows": sum(row["label_source"] == "human" for row in rows),
        "missing_expected_ids": sorted(expected_ids - ids),
        "unexpected_id_count": len(ids - expected_ids),
        "duplicate_id_count": len(rows) - len(ids),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--flow-data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--require-complete-flow", action="store_true")
    args = parser.parse_args()
    data = ROOT / "data"
    if not os.environ.get("CLASSIFIER_ARTIFACT"):
        parser.error("Set CLASSIFIER_ARTIFACT to the trained local artifact")
    source = args.flow_data_dir / ORIGINAL_RAW
    coverage = dataset_coverage(source)
    flow = load_natural_flow(args.flow_data_dir)
    if args.require_complete_flow and (
        coverage["missing_expected_ids"]
        or coverage["unexpected_id_count"]
        or coverage["duplicate_id_count"]
        or len(flow) != coverage["human_rows"]
        or coverage["human_rows"] != 1806
    ):
        raise ValueError(f"Incomplete organizer dataset or human labels: {coverage}")
    if not flow["resolution_type"].isin(DECISIONS).all():
        raise ValueError("The source flow contains an unknown reference decision")
    results, elapsed_cpu, readiness = run_flow(flow)
    report = summarize(flow, results, elapsed_cpu)
    report["dataset"].update(coverage)
    report["quality"] = compare_quality(
        flow, results, load_holdout_split(data), load_synthetic_train(data)
    )
    paths = [
        source,
        *(data / name for name in (HOLDOUT_TRAIN, HOLDOUT_VAL, HOLDOUT_TEST, SYNTHETIC_TRAIN)),
        data / "rag" / "gpb45_all_chunks.jsonl",
        data / "rag" / "gpb58" / "answerability-head.json",
        ROOT / "pipeline" / "agent_intake" / "safety_manifest.json",
        *[
            Path(os.environ[name])
            for name in ("CLASSIFIER_ARTIFACT", "AGENT_RETRIEVAL_INDEX")
            if os.environ.get(name)
        ],
    ]
    report["measurement"] = {
        "utc": datetime.now(UTC).isoformat(),
        "source_revision": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "readiness": readiness,
        "config": {
            name: os.environ.get(name)
            for name in (
                "AGENT_PROFILE",
                "AGENT_SAFETY_MODE",
                "AGENT_RETRIEVAL_MODEL",
                "AGENT_GROUNDING",
                "CLASSIFIER_CONFIDENCE_THRESHOLD",
                "AGENT_FAQ_CACHE_THRESHOLD",
            )
        },
        "environment": f"{platform.system()} {platform.machine()}, Python {platform.python_version()}",
        "packages": {
            name: version(name)
            for name in (
                "numpy",
                "pandas",
                "scikit-learn",
                "fastapi",
                "pydantic",
                "torch",
                "transformers",
            )
        },
        "input_sha256": {path.name: digest(path) for path in paths},
        "baseline": "GPB-49 LinearSVC, seed 42, train + synthetic_train, dedupe, norm_text",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
