"""Run from a clean interpreter, against the checkout in cwd. No external traffic."""

import argparse
import hashlib
import json
import os
import sqlite3
import sys
from collections import Counter
from contextlib import closing
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

RESTORED_SHA256 = "4da8d746e211d42c54e7a313d185104f0204a4c024076f4b294c89f61e0af4c3"


def restored_dataset(path):
    from scripts.run_final_batch import read_dataset_with_coverage

    rows, coverage = read_dataset_with_coverage(path)
    # PR 61 (4fbff71730e620f256ded20b043fe7c2e8005d70). Keep the CSV outside Git.
    if coverage["sha256"] != RESTORED_SHA256:
        raise ValueError("Expected the restored 2000-row export from 4fbff71")
    return rows, coverage


class LexicalProbe:
    """Stress the policy with a deterministic, deliberately permissive head."""

    identity = "simulated-bm25"
    threshold = 0.8314122425

    def __init__(self):
        from pipeline.retrieval.bm25 import BM25, tokenize_trigrams
        from pipeline.retrieval.chunks import DEFAULT_SOURCE, load_chunks

        self.chunks = load_chunks(DEFAULT_SOURCE)
        self.encoder = self
        self.index = BM25([c.text for c in self.chunks], tokenizer=tokenize_trigrams)

    def search_with_vector(self, query, *, product, version, chunk_ids):
        from pipeline.retrieval.chunks import SearchResult

        ids = {
            i
            for i, c in enumerate(self.chunks)
            if c.version == version
            and (product is None or c.product in product)
            and (chunk_ids is None or c.chunk_id in chunk_ids)
        }
        scores = self.index.scores(query, ids)
        return [
            SearchResult(chunk=self.chunks[i], score=scores[i], bm25_score=scores[i], dense_score=0)
            for i in sorted(scores, key=scores.__getitem__, reverse=True)[:3]
        ], None

    def score(self, query, passages):
        return [1.0] * len(passages)


class StressHead:
    threshold = LexicalProbe.threshold

    def score(self, *args):
        return 1.0


def diagnostic(item, events):
    details = {event["node"]: event["details"] for event in events}
    if "faq_diagnostic" in events[-1]["details"]:
        return events[-1]["details"]["faq_diagnostic"]
    # Older revisions expose a terminal cause, not every concurrent veto.
    final = events[-1]["details"]
    retrieval = details.get("retrieval", {})
    source = (retrieval.get("sources") or [{}])[0]
    classification = details.get("classification", {})
    delivered = final.get("reply_sent") and final.get("ticket_status") == "auto-resolved"
    gate = final.get("routing_rule") or (None if delivered else item["decision"])
    return {
        "classification": {
            k: classification.get(k)
            for k in ("category", "subcategory", "complexity", "priority", "source")
        },
        "category_confidence": classification.get("confidence"),
        "crm_status": "degraded" if details.get("crm", {}).get("degraded") else "available",
        "safety_flags": details.get("safety", {}).get("detector_reasons", []),
        "first_blocking_gate": gate,
        "all_blocking_flags": None,
        "retrieval_source_id": source.get("chunk_id"),
        "answerability_score": source.get("answerability_score"),
        "answerability_threshold": retrieval.get("answerability_threshold"),
        "cache_hit_type": retrieval.get("cache_layer"),
        "guardrail_result": "passed" if final.get("reply_verified") else None,
        "resolution_type": item["decision"],
        "delivery_status": "sent" if delivered else final.get("ticket_status"),
    }


def measure(observations):
    from pipeline.evaluation.text import normalize_text
    from sklearn.metrics import f1_score

    labeled = [
        (s, d) for s, d in observations if s["resolution_type"] in {"auto", "l2", "escalated"}
    ]
    auto = [(s, d) for s, d in labeled if d["contained"]]
    unique = {}
    for s, d in labeled:
        unique.setdefault(normalize_text(s["text"]), (s, d))

    def category_f1(pairs):
        return round(
            f1_score(
                [s["category"] for s, d in pairs],
                [d["category"] for s, d in pairs],
                average="macro",
                zero_division=0,
            ),
            6,
        )

    def recall(field, values, population):
        selected = [d for s, d in population if s[field] in values]
        return [sum(d["resolution_type"] == "escalated" for d in selected), len(selected)]

    return {
        "rows": len(observations),
        "routes": dict(Counter(d["resolution_type"] for s, d in observations)),
        "delivered_and_closed": sum(d["contained"] for s, d in observations),
        "eligible_before_retrieval": sum(
            d.get("eligible_before_retrieval") is True for s, d in observations
        ),
        "direct_card": sum(d.get("direct_card") is True for s, d in observations),
        "searched_requests": sum(bool(d.get("search_count")) for s, d in observations),
        "single_search_admission": [
            sum(d.get("search_admitted") is True for s, d in observations),
            sum(d.get("search_admitted") is not None for s, d in observations),
        ],
        "labeled": len(labeled),
        "auto_labeled": len(auto),
        "false_resolve": [sum(s["resolution_type"] != "auto" for s, d in auto), len(auto)],
        "critical": recall("priority", {"critical"}, labeled),
        "fraud": recall("category", {"fraud_security"}, labeled),
        "complaint": recall("category", {"complaint"}, labeled),
        "gold_escalated": recall("resolution_type", {"escalated"}, labeled),
        "vip_all": recall("client_segment", {"premium", "private"}, observations),
        "unique_labeled": len(unique),
        "unique_auto": sum(d["contained"] for s, d in unique.values()),
        "category_macro_f1": category_f1(labeled),
        "unique_category_macro_f1": category_f1(list(unique.values())),
        "gold_auto_funnel": dict(
            Counter(
                d["first_blocking_gate"] or "sent"
                for s, d in labeled
                if s["resolution_type"] == "auto"
            )
        ),
        "cache": dict(Counter(d["cache_hit_type"] or "none" for s, d in observations)),
        "max_auto_node_sum_ms": max(
            (d["node_sum_ms"] for s, d in observations if d["contained"]), default=None
        ),
        "median_routed_node_sum_ms": median(
            d["node_sum_ms"] for s, d in observations if not d["contained"]
        ),
    }


def run(client, db, rows, output, process):
    from scripts.run_dataset_batch import batches

    observations = []
    latencies = []
    started = perf_counter()
    with closing(sqlite3.connect(db)) as con, output.open("x", encoding="utf-8") as stream:
        for group, content in batches(rows):
            start = perf_counter()
            response = client.post("/v1/batch", json={"format": "jsonl", "content": content})
            latencies.append(round(perf_counter() - start, 3))
            response.raise_for_status()
            for source, item in zip(group, response.json()["items"], strict=True):
                if source["request_id"] != item["request_id"] or item["status"] != "accepted":
                    raise RuntimeError(f"Bad batch result at {source['request_id']}")
                events, ticket, delivery = con.execute(
                    """
                    SELECT trace_json, t.status, r.status FROM request_traces
                    LEFT JOIN tickets t USING(request_id)
                    LEFT JOIN sent_replies r USING(request_id) WHERE request_id=?""",
                    (item["internal_request_id"],),
                ).fetchone()
                events = json.loads(events)
                crm = next(e["details"] for e in events if e["node"] == "crm")
                if (
                    crm["source"] != "batch_profile"
                    or crm["segment"] != source["client_segment"]
                    or crm["degraded"]
                    or not crm["enriched"]
                    or crm["products"]
                    != len([p for p in source["active_products"].split(";") if p.strip()])
                ):
                    raise RuntimeError("Trusted CRM mismatch")
                if any(
                    e["node"] == "classification" and e["details"].get("source") != "sklearn"
                    for e in events
                ):
                    raise RuntimeError("Benchmark requires the trained classifier")
                if any(e["details"].get("external_call_count", 0) for e in events):
                    raise RuntimeError("External call recorded in offline batch")
                contained = (
                    item["decision"] == "auto" and ticket == "auto-resolved" and delivery == "sent"
                )
                if (item["decision"] == "auto") != contained:
                    raise RuntimeError("Unfinished inline decision")
                record = dict(
                    diagnostic(item, events),
                    request_id=source["request_id"],
                    category=item["category"],
                    contained=contained,
                    node_sum_ms=round(sum(e["duration_ms"] for e in events), 3),
                )
                print(json.dumps(record, ensure_ascii=False), file=stream)
                observations.append((source, record))
            stream.flush()
            print(output.stem, len(observations), latencies[-1], flush=True)
    memory = process.memory_info()
    return dict(
        measure(observations),
        load_rows=len(observations),
        external_calls=0,
        batch_seconds=latencies,
        wall_seconds=round(perf_counter() - started, 3),
        peak_wset_bytes=getattr(memory, "peak_wset", None),
        rss_bytes=memory.rss,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--classifier", type=Path, required=True)
    parser.add_argument("--simulate", action="store_true", help="BM25 + always-admit stress head")
    parser.add_argument("--warm", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    sys.path.insert(0, str(Path.cwd()))
    import psutil

    process = psutil.Process()
    if hasattr(process, "cpu_affinity"):
        process.cpu_affinity(process.cpu_affinity()[:1])

    attempts = []

    def no_network(event, args):
        if event == "socket.connect" and args[1][0] not in {"127.0.0.1", "::1"}:
            attempts.append(event)
            raise RuntimeError("Offline benchmark attempted a connection")

    sys.addaudithook(no_network)
    for key in tuple(os.environ):
        if key.startswith(("AGENT_", "SPLITTER_", "OPENROUTER_", "CLASSIFIER_", "REDIS_URL")):
            del os.environ[key]
    os.environ.update(
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        TOKENIZERS_PARALLELISM="false",
        AGENT_SAFETY_MODE="rules_only",
        L2_DRAFT_PROVIDER="rules",
        CLASSIFIER_ARTIFACT=str(args.classifier.resolve()),
    )
    from fastapi.testclient import TestClient
    from scripts.run_final_batch import _write_profiles

    rows, coverage = restored_dataset(args.dataset)
    warm = [dict(r, request_id="warm-" + r["request_id"]) for r in rows] if args.warm else []
    summary = {
        "mode": "simulated-bm25-always-admit" if args.simulate else "user2-minilm",
        "dataset_sha256": coverage["sha256"],
        "classifier_sha256": hashlib.sha256(args.classifier.read_bytes()).hexdigest(),
        "cpu_affinity": process.cpu_affinity() if hasattr(process, "cpu_affinity") else None,
    }
    with TemporaryDirectory() as temp:
        db = Path(temp) / "bench.sqlite3"
        profiles = Path(temp) / "profiles.csv"
        _write_profiles(profiles, rows + warm)
        os.environ.update(AGENT_DB_PATH=str(db), AGENT_BATCH_PROFILE_CSV=str(profiles))
        from pipeline.agent_intake.main import create_app

        if args.simulate:
            from pipeline.orchestrator.build import build_graph

            probe = LexicalProbe()

            def simulated(**kwargs):
                kwargs.update(retrieval=probe, reranker=probe, answerability=StressHead())
                return build_graph(**kwargs)

            with patch("pipeline.agent_intake.main.build_graph", side_effect=simulated):
                app = create_app(db, profile="development", allow_demo_auto=True)
        else:
            os.environ.update(AGENT_RETRIEVAL_MODEL="user2", AGENT_GROUNDING="1")
            app = create_app(db, profile="development", allow_demo_auto=True)
        with TestClient(app) as client:
            for phase, inputs in (("cold", rows), ("warm", warm)):
                if inputs:
                    summary[phase] = run(
                        client, db, inputs, args.output / f"{phase}.jsonl", process
                    )
                    if attempts:
                        raise RuntimeError("Blocked network attempt during offline batch")
                    (args.output / "summary.json").write_text(
                        json.dumps(summary, indent=2), encoding="utf-8"
                    )


if __name__ == "__main__":
    main()
