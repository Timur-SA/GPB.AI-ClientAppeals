"""Compare answerability on held-out questions and hard negatives, with fixed retrieval."""

import argparse
import csv
import json
from dataclasses import dataclass
from math import inf, nextafter
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
from pipeline.orchestrator.nodes.retrieval import PRODUCT_GROUPS
from pipeline.retrieval.chunks import DEFAULT_SOURCE, load_chunks
from pipeline.retrieval.config import INDEX_PATHS, create_encoder
from pipeline.retrieval.constraints import covers_quantitative_constraints
from pipeline.retrieval.index import HybridSearch
from pipeline.retrieval.reranker import EnglishRussianMiniLMReranker
from scripts.evaluate_gpb58 import RERANKERS
from scripts.gpb58_rule_baseline import supported_excerpt
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

RAG = Path("data/rag")
DIRECTORY = RAG / "gpb58"


@dataclass(frozen=True)
class Case:
    id: str
    split: str
    product: str
    version: str
    expected: frozenset[str]
    question: str


def load_cases() -> list[Case]:
    chunks = {c.chunk_id: c for c in load_chunks(DEFAULT_SOURCE)}
    seen: set[str] = set()
    result: list[Case] = []

    def add(
        split: str, product: str, version: str, expected: frozenset[str], question: str
    ) -> None:
        key = " ".join(question.casefold().replace("ё", "е").split()).rstrip("?!. ")
        if key in seen:
            return
        seen.add(key)
        result.append(Case(f"Q{len(result) + 1:04}", split, product, version, expected, question))

    def historical(name: str, split: str) -> None:
        with (RAG / name).open(encoding="utf-8", newline="") as file:
            for row in csv.reader(file, delimiter="\t"):
                question, labels = row[-2:]
                expected = frozenset(labels.split())
                products = {chunks[label].product for label in expected}
                product = next(
                    (name for name, group in PRODUCT_GROUPS.items() if products <= group), None
                )
                if product is None and len(products) == 1:
                    product = next(iter(products))
                if product is not None:
                    add(split, product, "1.0", expected, question)

    def diagnostic(name: str, split: str | None = None, *, only_negative: bool = False) -> None:
        with (DIRECTORY / name).open(encoding="utf-8", newline="") as file:
            for row in csv.DictReader(file, delimiter="\t"):
                expected = (
                    frozenset() if row["expected"] == "-" else frozenset(row["expected"].split())
                )
                if only_negative and expected:
                    continue
                add(
                    split or row["split"], row["product"], row["version"], expected, row["question"]
                )

    # Claim the held-out historical questions first to prevent exact duplicate leakage.
    historical("holdout.tsv", "test")
    diagnostic("answerability_new_negatives.tsv")
    # The new negative file uses holdout for test and train for model development.
    result[:] = [
        Case(
            c.id,
            "test" if c.split == "holdout" else c.split,
            c.product,
            c.version,
            c.expected,
            c.question,
        )
        for c in result
    ]
    for name in ("cases.tsv", "stress.tsv", "semantic_negatives.tsv"):
        diagnostic(name, "calibration")
    for name in ("questions.tsv", "check.tsv", "api_check.tsv", "confirmation.tsv"):
        historical(name, "train")
    for name in (
        "evidence_holdout.tsv",
        "evidence_followup.tsv",
        "evidence_regression.tsv",
        "evidence_release.tsv",
        "admission_final.tsv",
    ):
        diagnostic(name, "train")
    return result


def retrieve(
    cases: list[Case], index: Path, cache: Path, retrieval_model: str = "bge"
) -> list[dict]:
    if cache.exists():
        rows = [json.loads(line) for line in cache.read_text(encoding="utf-8").splitlines()]
        if [
            (
                r["id"],
                r["question"],
                r["split"],
                sorted(r["expected"]),
                r["product"],
                r["version"],
                r.get("retrieval_model", "bge"),
            )
            for r in rows
        ] != [
            (
                c.id,
                c.question,
                c.split,
                sorted(c.expected),
                c.product,
                c.version,
                retrieval_model,
            )
            for c in cases
        ]:
            raise ValueError("Candidate cache does not match the cases")
        return rows
    engine = HybridSearch(DEFAULT_SOURCE, index, create_encoder(retrieval_model))
    model = EnglishRussianMiniLMReranker()
    rows = []
    for case in cases:
        products = PRODUCT_GROUPS.get(case.product, frozenset({case.product}))
        hits = engine.search(case.question, product=products, version=case.version, top_k=3)
        scores = model.score(case.question, [h.chunk.text for h in hits]) if hits else []
        ranked = sorted(zip(scores, hits, strict=True), key=lambda pair: pair[0], reverse=True)
        rows.append(
            {
                "id": case.id,
                "question": case.question,
                "split": case.split,
                "expected": sorted(case.expected),
                "product": case.product,
                "version": case.version,
                "retrieval_model": retrieval_model,
                "hits": [{"id": h.chunk.chunk_id, "score": score} for score, h in ranked],
            }
        )
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8"
    )
    return rows


def metrics(
    rows: list[dict], predictions: list[tuple[float, str, str]], threshold: float, split: str
) -> dict:
    selected = [(r, p) for r, p in zip(rows, predictions, strict=True) if r["split"] == split]
    admitted = [(r, p) for r, p in selected if p[1] and p[0] >= threshold]
    correct = sum(p[1] in r["expected"] for r, p in admitted)
    false = sum(not r["expected"] for r, p in admitted)
    wrong_source = len(admitted) - correct - false
    positives = sum(bool(r["expected"]) for r, _ in selected)
    return {
        "correct": correct,
        "positive": positives,
        "false": false,
        "negative": len(selected) - positives,
        "wrong_source": wrong_source,
    }


def report(
    name: str,
    rows: list[dict],
    predictions: list[tuple[float, str, str]],
    out: Path,
    *,
    fixed: float | None = None,
) -> None:
    calibration = [
        (r, p) for r, p in zip(rows, predictions, strict=True) if r["split"] == "calibration"
    ]
    wrong = [p[0] for r, p in calibration if p[1] and p[1] not in r["expected"]]
    threshold = fixed if fixed is not None else nextafter(max(wrong), inf) if wrong else -inf
    # Also report a second operating point tolerating at most 5% unsupported calibration questions.
    candidates = sorted({p[0] for _, p in calibration if p[1]} | {inf})
    limit = sum(not r["expected"] for r, _ in calibration) // 20
    safe = [
        t
        for t in candidates
        if (m := metrics(rows, predictions, t, "calibration"))["false"] <= limit
        and m["wrong_source"] == 0
    ]
    balanced = (
        max(safe, key=lambda t: (metrics(rows, predictions, t, "calibration")["correct"], -t))
        if safe
        else inf
    )
    records = {
        "name": name,
        "threshold": threshold if np.isfinite(threshold) else str(threshold),
        "balanced_threshold": balanced if np.isfinite(balanced) else str(balanced),
        "strict": {
            s: metrics(rows, predictions, threshold, s)
            for s in ("train", "calibration", "test", "final")
        },
        "balanced": {
            s: metrics(rows, predictions, balanced, s) for s in ("calibration", "test", "final")
        },
        "predictions": [
            {
                "id": r["id"],
                "score": score if np.isfinite(score) else None,
                "source": source,
                "excerpt": excerpt,
            }
            for r, (score, source, excerpt) in zip(rows, predictions, strict=True)
        ],
    }
    print(
        name,
        "threshold",
        threshold,
        records["strict"],
        "balanced",
        balanced,
        records["balanced"],
        flush=True,
    )
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{name}.json").write_text(
        json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def pair_features(model, question: str, passages: list[str]) -> np.ndarray:
    tokens = model.tokenizer(
        [question] * len(passages),
        passages,
        padding=True,
        truncation=True,
        max_length=512,
        return_tensors="pt",
    )
    with model.torch.inference_mode():
        output = model.model(**tokens, output_hidden_states=True)
    hidden = output.hidden_states[-1][:, 0, :].float().cpu().numpy()
    logits = output.logits.float().cpu().numpy()
    return np.concatenate([hidden, logits], axis=1)


def learned(rows: list[dict], chunks: dict, model_name: str, out: Path) -> None:
    model = RERANKERS[model_name]()
    all_features = []
    labels = []
    training = []
    widths = []
    timings = []
    for row in rows:
        passages = [chunks[h["id"]].text for h in row["hits"]]
        widths.append(len(passages))
        if not passages:
            continue
        start = perf_counter()
        values = pair_features(model, row["question"], passages)
        timings.append((perf_counter() - start) * 1000)
        all_features.append(values)
        labels.extend(h["id"] in row["expected"] for h in row["hits"])
        training.extend([row["split"] == "train"] * len(passages))
    features = np.concatenate(all_features)
    y = np.asarray(labels)
    train = np.asarray(training)
    print(
        model_name,
        "training pairs",
        int(train.sum()),
        "positive",
        int(y[train].sum()),
        "median features ms",
        round(median(timings), 1),
        flush=True,
    )
    classifier = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000, random_state=58),
    )
    classifier.fit(features[train], y[train])
    scores = classifier.predict_proba(features)[:, 1]
    predictions = []
    offset = 0
    for row, width in zip(rows, widths, strict=True):
        if width:
            index = int(np.argmax(scores[offset : offset + width]))
            hit = row["hits"][index]
            predictions.append((float(scores[offset + index]), hit["id"], ""))
        else:
            predictions.append((-inf, "", ""))
        offset += width
    report(f"learned-{model_name}", rows, predictions, out)


def semantic_gate(rows: list[dict], out: Path, model_name: str) -> None:
    encoder = create_encoder("bge") if model_name == "bge" else create_encoder("user2")
    features = []
    labels = []
    training = []
    for row in rows:
        vector = encoder.query(row["question"])
        top = next(iter(row["hits"]), None)
        if top is None:
            features.append(np.concatenate([vector, [-2.0]]))
        else:
            features.append(np.concatenate([vector, [top["score"] / 5.0]]))
        labels.append(bool(top and top["id"] in row["expected"]))
        training.append(row["split"] == "train")
    x = np.asarray(features)
    y = np.asarray(labels)
    train = np.asarray(training)
    classifier = LogisticRegression(C=20.0, class_weight="balanced", max_iter=1000, random_state=58)
    classifier.fit(x[train], y[train])
    scores = classifier.predict_proba(x)[:, 1]
    predictions = [
        (float(score), row["hits"][0]["id"], "") if row["hits"] else (-inf, "", "")
        for row, score in zip(rows, scores, strict=True)
    ]
    report(f"semantic-{model_name}", rows, predictions, out)
    results_path = out / f"semantic-{model_name}.json"
    results = json.loads(results_path.read_text(encoding="utf-8"))
    threshold = results["balanced_threshold"]
    if not isinstance(threshold, float) or not 0 < threshold < 1:
        raise ValueError("Invalid calibrated answerability threshold")
    # The extra veto uses the fixed threshold and the same top candidate.
    # Keep its diagnostic results separate from the original model evaluation.
    chunks = {chunk.chunk_id: chunk for chunk in load_chunks(DEFAULT_SOURCE)}
    guarded = [
        prediction
        if prediction[1] and covers_quantitative_constraints(row["question"], chunks[prediction[1]])
        else (-inf, "", "")
        for row, prediction in zip(rows, predictions, strict=True)
    ]
    results["with_constraints"] = {
        split: metrics(rows, guarded, threshold, split)
        for split in ("calibration", "test", "final")
    }
    results_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    artifact = {
        "format_version": 1,
        "encoder": encoder.identity,
        "reranker": EnglishRussianMiniLMReranker.model_id
        + "@"
        + EnglishRussianMiniLMReranker.revision,
        "score_scale": 5.0,
        "threshold": threshold,
        "coefficients": classifier.coef_[0].tolist(),
        "intercept": float(classifier.intercept_[0]),
        "training_examples": int(train.sum()),
        "calibration_examples": sum(r["split"] == "calibration" for r in rows),
    }
    head_name = (
        "answerability-head.json" if model_name == "bge" else "answerability-head-user2.json"
    )
    (out / head_name).write_text(json.dumps(artifact, indent=2) + "\n", encoding="utf-8")


def semantic_pairs(rows: list[dict], chunks: dict, out: Path, index: Path) -> None:
    encoder = create_encoder("bge")
    with np.load(index, allow_pickle=False) as saved:
        passage_vectors = saved["vectors"]
    passage_map = dict(zip(chunks, passage_vectors, strict=True))
    query_vectors = np.stack([encoder.query(row["question"]) for row in rows])
    labels = []
    training = []
    features = []
    widths = []
    for row, vector in zip(rows, query_vectors, strict=True):
        widths.append(len(row["hits"]))
        for hit in row["hits"]:
            passage = passage_map[hit["id"]]
            # Question embedding captures the information requested; the interaction
            # and similarity capture whether the candidate addresses that request.
            interaction = vector * passage * np.sqrt(encoder.dimension)
            features.append(
                np.concatenate([vector, interaction, [float(vector @ passage), hit["score"] / 5.0]])
            )
            labels.append(hit["id"] in row["expected"])
            training.append(row["split"] == "train")
    x = np.asarray(features)
    y = np.asarray(labels)
    train = np.asarray(training)
    classifier = LogisticRegression(C=20.0, class_weight="balanced", max_iter=1000, random_state=58)
    classifier.fit(x[train], y[train])
    scores = classifier.predict_proba(x)[:, 1]
    predictions = []
    offset = 0
    for row, width in zip(rows, widths, strict=True):
        if width:
            selected = int(np.argmax(scores[offset : offset + width]))
            predictions.append((float(scores[offset + selected]), row["hits"][selected]["id"], ""))
        else:
            predictions.append((-inf, "", ""))
        offset += width
    report("semantic-bge-pair", rows, predictions, out)

    # An independent query-scope classifier plus the original first candidate.
    # This tests whether adding explicit query-level labels improves generalization.
    q_train = np.asarray([r["split"] == "train" for r in rows], dtype=np.bool_)
    q_labels = np.asarray([bool(r["expected"]) for r in rows], dtype=np.bool_)
    scope = LogisticRegression(C=20.0, class_weight="balanced", max_iter=1000, random_state=58)
    scope.fit(query_vectors[q_train], q_labels[q_train])
    probabilities = scope.predict_proba(query_vectors)[:, 1]
    for ratio in (0.25, 0.5):
        predictions = []
        for row, probability in zip(rows, probabilities, strict=True):
            if row["hits"]:
                top = row["hits"][0]
                relevance = 1 / (1 + np.exp(-top["score"] / 2.0))
                combined = probability ** (1 - ratio) * relevance**ratio
                predictions.append((float(combined), top["id"], ""))
            else:
                predictions.append((-inf, "", ""))
        report(f"scope-bge-{ratio}", rows, predictions, out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--retrieval-model", choices=INDEX_PATHS, default="bge")
    parser.add_argument("--learned", choices=tuple(RERANKERS), action="append", default=[])
    parser.add_argument("--qa", type=Path, action="append", default=[])
    parser.add_argument("--semantic", choices=("bge", "user2-small"), action="append", default=[])
    parser.add_argument("--policy-negatives", action="store_true")
    parser.add_argument("--policy-development", action="store_true")
    parser.add_argument("--final-holdout", action="store_true")
    parser.add_argument("--qwen-judge", choices=("multi", "pair"), action="append", default=[])
    parser.add_argument("--qwen-calibration-only", action="store_true")
    parser.add_argument("--semantic-pairs", action="store_true")
    args = parser.parse_args()
    cases = load_cases()
    rows = retrieve(cases, args.index, args.cache, args.retrieval_model)
    for enabled, filename in (
        (args.policy_negatives, "answerability_policy_negatives.tsv"),
        (args.policy_development, "answerability_policy_development.tsv"),
        (args.final_holdout, "answerability_final_holdout.tsv"),
    ):
        if enabled:
            with (DIRECTORY / filename).open(encoding="utf-8", newline="") as source:
                extra = [
                    Case(
                        r["id"],
                        r["split"],
                        r["product"],
                        r["version"],
                        frozenset() if r["expected"] == "-" else frozenset(r["expected"].split()),
                        r["question"],
                    )
                    for r in csv.DictReader(source, delimiter="\t")
                ]
            rows += retrieve(
                extra,
                args.index,
                args.cache.with_name(Path(filename).stem + "-candidates.jsonl"),
                args.retrieval_model,
            )
    chunks = {c.chunk_id: c for c in load_chunks(DEFAULT_SOURCE)}
    print(
        {
            s: (
                sum(r["split"] == s and bool(r["expected"]) for r in rows),
                sum(r["split"] == s and not r["expected"] for r in rows),
            )
            for s in ("train", "calibration", "test", "final")
        },
        flush=True,
    )
    baseline = []
    rerank = []
    for row in rows:
        top = next(iter(row["hits"]), None)
        rerank.append((top["score"], top["id"], "") if top else (-inf, "", ""))
        accepted = next(
            (
                (hit["score"], hit["id"], excerpt)
                for hit in row["hits"]
                if (
                    excerpt := supported_excerpt(
                        row["question"], chunks[hit["id"]], hit["score"], version=row["version"]
                    )
                )
            ),
            (-inf, "", ""),
        )
        baseline.append(accepted)
    report("existing-rules", rows, baseline, args.out, fixed=-3.0)
    report("reranker-only", rows, rerank, args.out)
    for model_name in args.learned:
        learned(rows, chunks, model_name, args.out)
    for model_name in args.semantic:
        semantic_gate(rows, args.out, model_name)
    if args.semantic_pairs:
        semantic_pairs(rows, chunks, args.out, args.index)
    for path in args.qa:
        from scripts.gpb58_onnx_qa import OnnxQA

        model = OnnxQA(path)
        predictions = []
        timings = []
        for row in rows:
            start = perf_counter()
            options = []
            for hit in row["hits"]:
                score, excerpt = model.extract(row["question"], chunks[hit["id"]].text)
                if excerpt:
                    options.append((score, hit["id"], excerpt))
            predictions.append(max(options, default=(-inf, "", "")))
            timings.append((perf_counter() - start) * 1000)
        print(path.name, "median QA ms", round(median(timings), 1), flush=True)
        report(path.name, rows, predictions, args.out)

    for mode in args.qwen_judge:
        from scripts.gpb58_qwen_judge import QwenJudge

        judge = QwenJudge()
        selected = [
            row
            for row in rows
            if row["split"] == "calibration"
            or (not args.qwen_calibration_only and row["split"] in {"test", "final"})
        ]
        predictions = []
        timings = []
        for row in selected:
            passages = [chunks[hit["id"]].text for hit in row["hits"]]
            start = perf_counter()
            score, source_index = (
                judge.judge_pairwise(row["question"], passages)
                if mode == "pair"
                else judge.judge(row["question"], passages)
            )
            timings.append((perf_counter() - start) * 1000)
            predictions.append(
                (score, row["hits"][source_index]["id"], passages[source_index])
                if source_index is not None
                else (-inf, "", "")
            )
        print("Qwen", mode, "median judge ms", round(median(timings), 1), flush=True)
        report(f"qwen35-08b-{mode}", selected, predictions, args.out)


if __name__ == "__main__":
    main()
