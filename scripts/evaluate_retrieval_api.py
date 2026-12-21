"""Сравнить две модели через рабочий API на одних и тех же обращениях."""

import argparse
import csv
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline.retrieval import index
from pipeline.retrieval.chunks import DEFAULT_SOURCE, Chunk, load_chunks
from pipeline.retrieval.config import INDEX_PATHS
from scripts.evaluate_retrieval import Question, quality, rank, read_questions, reference_rrf

type Scores = dict[int, float]


def only_dense(dense: Scores, _words: Scores, _parts: Scores) -> Scores:
    return dense


def linear_80_20(dense: Scores, words: Scores, _parts: Scores) -> Scores:
    meaning = index.normalize_scores(dense)
    lexical = index.normalize_scores({i: words.get(i, 0.0) for i in dense})
    return {i: 0.8 * meaning[i] + 0.2 * lexical[i] for i in dense}


def old_rrf(dense: Scores, words: Scores, _parts: Scores) -> Scores:
    return {
        i: -position
        for position, i in enumerate(
            reference_rrf(rank(dense), rank(words), constant=5, dense_weight=2)
        )
    }


def send(client: TestClient, question: Question, documents: dict[str, Chunk]) -> dict:
    start = perf_counter()
    response = client.post(
        "/v1/messages",
        json={
            "text": question.text,
            "channel": "web_chat",
            "client_id": "test-client",
            "attachments_meta": [],
            "timestamp": "2026-12-16T12:00:00+03:00",
        },
    )
    post_ms = (perf_counter() - start) * 1000
    response.raise_for_status()
    result = response.json()
    response = client.get(f"/v1/requests/{result['request_id']}/trace")
    response.raise_for_status()
    events = {event["node"]: event for event in response.json()["trace"]}
    classification = events.get("classification", {}).get("details", {})
    if classification and classification["source"] != "sklearn":
        raise RuntimeError("Для сравнения нужен обученный классификатор sklearn")
    event = events.get("retrieval")
    details = event["details"] if event else {}
    sources = details.get("sources", [])
    for source in sources:
        chunk = documents[source["chunk_id"]]
        if (
            chunk.product not in details["products"]
            or str(chunk.source_url) != source["source_url"]
            or chunk.version != details["version"]
        ):
            raise RuntimeError(f"Источник не прошёл проверку фильтра или ссылки: {source}")

    top = [source["chunk_id"] for source in sources]
    metrics = quality(top, question.expected)
    if event is None:
        outcome = "skipped"
    elif event["status"] != "ok":
        raise RuntimeError(f"Ошибка узла поиска: {event['details']}")
    elif not any(
        documents[item].product in details["products"]
        and documents[item].version == details["version"]
        for item in question.expected
    ):
        outcome = "filtered"
    else:
        outcome = "hit" if metrics["Hit@3"] else "rank_miss"
    return {
        "query": question.text,
        "group": question.group,
        "classification": classification.get("category", ""),
        "decision": result["decision"],
        "reasons": " ".join(result["reasons"]),
        "products": " ".join(details.get("products", [])),
        "outcome": outcome,
        "expected": " ".join(sorted(question.expected)),
        "top3": " ".join(top),
        "post_ms": round(post_ms, 3),
        "retrieval_ms": event["duration_ms"] if event else "",
        "Hit@1": int(metrics["Hit@1"]),
        "Hit@3": int(metrics["Hit@3"]),
    }


def report(model: str, method: str, split: str, rows: list[dict]) -> None:
    counts = {
        outcome: sum(row["outcome"] == outcome for row in rows)
        for outcome in ("skipped", "filtered", "rank_miss", "hit")
    }
    eligible = [row for row in rows if row["outcome"] in ("rank_miss", "hit")]
    first = sum(row["Hit@1"] for row in eligible)
    print(f"{model} · {method} · {split} · {counts} · Hit@1 {first}/{len(eligible)}", flush=True)
    if eligible:
        for measure in ("post_ms", "retrieval_ms"):
            p50, p95 = np.percentile([row[measure] for row in eligible], [50, 95])
            print(f"  {measure} p50={p50:.2f} мс p95={p95:.2f} мс", flush=True)


def main() -> None:
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--classifier", type=Path, default=Path("artifacts/classifier.pkl"))
    parser.add_argument(
        "--workers", type=int, default=1, help="Сколько запросов отправлять параллельно"
    )
    parser.add_argument(
        "--compare-ranking", action="store_true", help="Сравнить также Dense, RRF-5 и Linear 80/20"
    )
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers должен быть положительным")
    if not args.classifier.is_file():
        parser.error(f"Нет обученного классификатора: {args.classifier}")
    for path in INDEX_PATHS.values():
        if not path.is_file():
            parser.error(f"Сначала соберите индекс: {path}")
    torch.set_num_threads(4)
    documents = {chunk.chunk_id: chunk for chunk in load_chunks(DEFAULT_SOURCE)}
    splits = ("holdout.tsv", "confirmation.tsv", "api_check.tsv")
    methods = {"Linear + trigrams": index.combine_scores}
    if args.compare_ranking:
        methods.update({"Dense": only_dense, "RRF-5": old_rrf, "Linear 80/20": linear_80_20})
    rows = []
    with (
        TemporaryDirectory() as temp,
        patch.dict(
            os.environ,
            {
                "CLASSIFIER_ARTIFACT": str(args.classifier),
                "AGENT_DB_PATH": f"{temp}/module.db",
                "AGENT_RETRIEVAL_INDEX": "",
                "AGENT_RETRIEVAL_MODEL": "",
            },
        ),
    ):
        from pipeline.agent_intake.main import create_app

        for model, path in INDEX_PATHS.items():
            with patch.dict(
                os.environ,
                {
                    "AGENT_RETRIEVAL_MODEL": model,
                    "AGENT_RETRIEVAL_INDEX": str(path),
                    "AGENT_RETRIEVAL_VERSION": "1.0",
                },
            ):
                app = create_app(Path(temp) / f"{model}.db")
                with TestClient(app) as client, ThreadPoolExecutor(args.workers) as executor:
                    warmup = Question(
                        "Как оплатить по QR коду через СБП?", frozenset({"transfers-v1.0-7"})
                    )
                    for _ in range(5):
                        send(client, warmup, documents)
                    for method, scorer in methods.items():
                        with patch.object(index, "combine_scores", scorer):
                            for split in splits:
                                queries = read_questions(
                                    DEFAULT_SOURCE.with_name(split), set(documents)
                                )
                                if args.workers == 1:
                                    result = [
                                        send(client, question, documents) for question in queries
                                    ]
                                else:
                                    submit = partial(send, client, documents=documents)
                                    result = list(executor.map(submit, queries))
                                report(model, method, split, result)
                                rows.extend(
                                    {"model": model, "method": method, "split": split, **row}
                                    for row in result
                                )
                del app, client

    routes = {}
    for row in rows:
        key = row["split"], row["query"]
        route = tuple(row[field] for field in ("decision", "reasons", "classification", "products"))
        if routes.setdefault(key, route) != route:
            raise RuntimeError(f"Вариант поиска изменил маршрутизацию: {row['query']}")
    args.csv.parent.mkdir(parents=True, exist_ok=True)
    with args.csv.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
