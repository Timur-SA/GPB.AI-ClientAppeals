"""Бейзлайн NLP-классификатора клиентских обращений.

Модель использует только текст: ни CRM, ни сегмент клиента, ни канал, ни
историю обращений. Правила про повторные обращения, VIP/private-сегмент и
прочие бизнес-ограничения настраиваются позже поверх предсказаний.

Данные и протокол оценки общие для проекта — пакет ``pipeline.evaluation``:
только очищенные датасеты, разбиение по текстовым шаблонам и macro-F1.

Режимы замера (--scope):

    core          (по умолчанию) метрика только на уникальных шаблонах:
                  один представитель на шаблон, 41 точка. Строки с разными
                  масками PII не добавляют информации, а только искажают
                  веса шаблонов внутри класса. Это режим для сравнения
                  моделей и выбора финальной.
    presentation  core плюс замеры на строках выгрузки: ``cleaned`` (844
                  уникальных текста) и ``raw`` (1805 размеченных строк).
                  Нужны для отчёта и демо; выбор модели по ним не делается,
                  потому что интервал там фиктивно узкий — это те же
                  предсказания шаблонов, размноженные по частоте копий.

Обучение по умолчанию дедуплицируется по шаблону: дубли — псевдо-репликация
(686 строк исходника = 29 шаблонов). Дисбаланс классов регулируется
``class_weight``, а не количеством копий. Ключ ``--keep-duplicates``
возвращает прежнее поведение.

Протоколы (--protocol):

    cv       GroupKFold по 41 шаблону, синтетика всегда в обучении. Каждый
             шаблон побывает в тесте. Основной режим сравнения моделей.
    holdout  Фиксированное разбиение проекта (GPB-78): контрольное число на
             неизменной отложенной части — 158 строк, 12 шаблонов, 7 категорий.
    both     Оба протокола в одной сводке.

Запуск:
    python -m exp.classification_baseline
    python -m exp.classification_baseline --scope presentation
    python -m exp.classification_baseline --protocol both --extra-eval
    python -m exp.classification_baseline --train-source synthetic --model svc
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from pipeline.evaluation import (  # noqa: E402
    DEFAULT_FOLDS,
    TARGETS,
    Fold,
    HoldoutSplit,
    confusion_table,
    dedupe_templates,
    evaluate,
    expand_predictions,
    grouped_folds,
    load_holdout_split,
    load_original_labelled,
    load_original_raw,
    load_synthetic_test,
    load_synthetic_train,
    per_class_table,
    top_confusions,
)

DEFAULT_OUT_DIR = PROJECT_DIR / "results" / "baseline"
MODELS = ("svc", "logreg", "nb", "dummy")


def build_pipeline(model_name: str, seed: int) -> Pipeline:
    """TF-IDF по словам и символьным n-граммам + линейный классификатор."""
    features = FeatureUnion(
        [
            (
                "word",
                TfidfVectorizer(
                    analyzer="word",
                    ngram_range=(1, 2),
                    min_df=1,
                    sublinear_tf=True,
                ),
            ),
            (
                "char",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(2, 5),
                    min_df=2,
                    sublinear_tf=True,
                ),
            ),
        ]
    )

    if model_name == "svc":
        classifier = LinearSVC(C=0.5, class_weight="balanced", random_state=seed)
    elif model_name == "logreg":
        classifier = LogisticRegression(
            C=10.0,
            class_weight="balanced",
            max_iter=3000,
            random_state=seed,
        )
    elif model_name == "nb":
        classifier = ComplementNB(alpha=0.3)
    elif model_name == "dummy":
        classifier = DummyClassifier(strategy="most_frequent", random_state=seed)
    else:
        raise ValueError(f"Неизвестная модель: {model_name}")

    return Pipeline([("features", features), ("clf", classifier)])


def build_train(
    source: str,
    original: pd.DataFrame,
    synthetic: pd.DataFrame,
    *,
    target: str,
    dedupe: bool = True,
) -> pd.DataFrame:
    """Собирает обучение из очищенных текстов и/или сгенерированных обращений.

    По умолчанию копии шаблонов удаляются: 686 строк исходника дают 29
    уникальных векторов, остальное — псевдо-репликация, которая перекашивает
    веса внутри классов и калибровку уверенности.
    """
    parts: list[pd.DataFrame] = []
    if source in ("both", "original"):
        parts.append(original)
    if source in ("both", "synthetic"):
        parts.append(synthetic)
    if not parts:
        raise ValueError(f"Пустой источник обучения: {source}")

    train = pd.concat(parts, ignore_index=True)
    if dedupe:
        train = dedupe_templates(train, label=target)
    return train


def predict_confidence(pipeline: Pipeline, texts: np.ndarray) -> np.ndarray:
    """Уверенность: вероятность или softmax от margin LinearSVC."""
    classifier = pipeline.named_steps["clf"]
    if hasattr(classifier, "predict_proba"):
        return pipeline.predict_proba(texts).max(axis=1)

    scores = np.atleast_2d(pipeline.decision_function(texts))
    if scores.shape[1] == 1:
        scores = np.hstack([-scores, scores])
    scores = scores - scores.max(axis=1, keepdims=True)
    exp = np.exp(scores)
    return (exp / exp.sum(axis=1, keepdims=True)).max(axis=1)


def predict_frame(
    pipeline: Pipeline,
    frame: pd.DataFrame,
    target: str,
    text_column: str,
) -> pd.DataFrame:
    """Предсказания по выборке в формате, пригодном для отчётов и агента."""
    texts = frame[text_column].to_numpy()
    result = frame[["request_id", "text", "norm_text", target]].copy()
    result = result.rename(columns={target: "true"})
    result["pred"] = pipeline.predict(texts)
    result["confidence"] = predict_confidence(pipeline, texts)
    return result


def metrics_row(
    target: str,
    model_name: str,
    eval_set: str,
    unit: str,
    frame: pd.DataFrame,
) -> dict:
    """Строка сводки. ``unit`` — на чём считается метрика: шаблоны или строки."""
    scored = dedupe_templates(frame) if unit == "templates" else frame
    metrics = evaluate(scored["true"], scored["pred"].to_numpy())
    return {
        "model": model_name,
        "target": target,
        "eval_set": eval_set,
        "unit": unit,
        "n": metrics["n"],
        "macro_f1": metrics["macro_f1"],
        "accuracy": metrics["accuracy"],
        "weighted_f1": metrics["weighted_f1"],
    }


def run_cv(
    folds: list[Fold],
    target: str,
    model_name: str,
    source: str,
    synthetic: pd.DataFrame,
    text_column: str,
    seed: int,
    dedupe: bool,
) -> tuple[pd.DataFrame, list[dict]]:
    """OOF-предсказания по фолдам и метрики каждой итерации."""
    parts: list[pd.DataFrame] = []
    fold_rows: list[dict] = []

    for fold in folds:
        train = build_train(
            source,
            fold.train,
            synthetic,
            target=target,
            dedupe=dedupe,
        )
        pipeline = build_pipeline(model_name, seed)
        pipeline.fit(train[text_column].to_numpy(), train[target].to_numpy())

        predicted = predict_frame(pipeline, fold.test, target, text_column)
        predicted["fold"] = fold.name
        parts.append(predicted)

        templates = dedupe_templates(predicted)
        fold_metrics = evaluate(templates["true"], templates["pred"].to_numpy())
        fold_rows.append(
            {
                "target": target,
                "model": model_name,
                "fold": fold.name,
                "n": int(len(templates)),
                "macro_f1": fold_metrics["macro_f1"],
            }
        )

    return pd.concat(parts, ignore_index=True), fold_rows


def run_holdout(
    split: HoldoutSplit,
    target: str,
    model_name: str,
    source: str,
    synthetic: pd.DataFrame,
    text_column: str,
    seed: int,
    dedupe: bool,
) -> dict[str, pd.DataFrame]:
    """Предсказания на фиксированной отложенной части проекта."""
    train = build_train(
        source,
        split.train,
        synthetic,
        target=target,
        dedupe=dedupe,
    )
    pipeline = build_pipeline(model_name, seed)
    pipeline.fit(train[text_column].to_numpy(), train[target].to_numpy())

    return {
        "val": predict_frame(pipeline, split.val, target, text_column),
        "test": predict_frame(pipeline, split.test, target, text_column),
        "holdout": predict_frame(pipeline, split.holdout, target, text_column),
    }


def plot_confusion(matrix: pd.DataFrame, path: Path, title: str) -> None:
    plt.figure(figsize=(10, 8))
    sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues", cbar=False)
    plt.title(title)
    plt.xlabel("Предсказанный класс")
    plt.ylabel("Истинный класс")
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()


def write_summary_markdown(
    path: Path,
    summary: pd.DataFrame,
    best_models: dict[str, str],
    primary: str,
    meta: list[str],
) -> None:
    columns = [
        "model",
        "target",
        "eval_set",
        "unit",
        "n",
        "macro_f1",
        "macro_f1_std",
        "accuracy",
    ]
    lines = ["# Бейзлайн NLP-классификатора", "", *meta, "", "## Сводка по моделям", ""]
    lines.append("| " + " | ".join(columns) + " |")
    lines.append("|" + "---|" * len(columns))

    for _, row in summary.iterrows():
        cells = []
        for column in columns:
            value = row.get(column)
            if value is None or (isinstance(value, float) and np.isnan(value)):
                cells.append("—")
            elif isinstance(value, float):
                cells.append(f"{value:.4f}")
            else:
                cells.append(str(value))
        lines.append("| " + " | ".join(cells) + " |")

    lines += ["", "## Модель для детальных отчётов", ""]
    lines += [f"- {target}: `{model}`" for target, model in best_models.items()]
    lines += [
        "",
        f"Модель выбрана по `macro_f1` на шаблонах, протокол `{primary}`.",
        "`unit` = `templates` — основная оценка (один представитель шаблона);",
        "`unit` = `rows` — замер для презентации, взвешен по частоте копий.",
        "",
    ]

    path.write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Бейзлайн NLP-классификатора обращений по тексту (без CRM-контекста)",
    )
    parser.add_argument(
        "--scope",
        choices=("core", "presentation"),
        default="core",
        help=(
            "core — метрики только на уникальных шаблонах (для сравнения моделей); "
            "presentation — дополнительно на очищенной (844) и сырой (1805) выгрузке"
        ),
    )
    parser.add_argument(
        "--protocol",
        choices=("cv", "holdout", "both"),
        default="cv",
        help="схема оценки: кросс-валидация по шаблонам, фиксированный holdout или обе",
    )
    parser.add_argument(
        "--folds",
        type=int,
        default=DEFAULT_FOLDS,
        help="число фолдов кросс-валидации",
    )
    parser.add_argument(
        "--train-source",
        choices=("both", "original", "synthetic"),
        default="both",
        help="из чего собирать обучение: очищенные тексты, сгенерированные или оба",
    )
    parser.add_argument(
        "--keep-duplicates",
        action="store_true",
        help="оставить копии шаблонов в обучении (по умолчанию дедупликация по шаблону)",
    )
    parser.add_argument(
        "--model",
        choices=(*MODELS, "all"),
        default="all",
        help="модель или сравнение всех моделей",
    )
    parser.add_argument(
        "--targets",
        nargs="+",
        choices=TARGETS,
        default=list(TARGETS),
        help="целевые метки (по умолчанию все четыре)",
    )
    parser.add_argument(
        "--raw-text",
        action="store_true",
        help="не нормализовать PII-маски в тексте",
    )
    parser.add_argument(
        "--extra-eval",
        action="store_true",
        help="дополнительно замерить метрики на synthetic_test.csv",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="куда сохранять метрики и отчёты",
    )
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    text_column = "text" if args.raw_text else "norm_text"
    models = list(MODELS) if args.model == "all" else [args.model]
    protocols = ["cv", "holdout"] if args.protocol == "both" else [args.protocol]
    primary = "cv" if "cv" in protocols else "holdout"

    if args.scope == "presentation" and "cv" not in protocols:
        raise SystemExit(
            "scope=presentation требует протокол cv (или both): строки выгрузки "
            "разворачиваются только из out-of-fold предсказаний шаблонов"
        )

    print("Загрузка очищенных датасетов")
    original = load_original_labelled()
    synthetic = load_synthetic_train()
    split = load_holdout_split()

    folds: list[Fold] = []
    if "cv" in protocols:
        folds = grouped_folds(original, n_splits=args.folds)
        print(
            f"Кросс-валидация: {len(folds)} фолдов по {original['norm_text'].nunique()} шаблонам, "
            f"{len(original)} строк, {original['category'].nunique()} категорий"
        )

    if "holdout" in protocols:
        print(
            f"Holdout: train {len(split.train)} / val {len(split.val)} / test {len(split.test)}, "
            f"в отложенной части {split.holdout['norm_text'].nunique()} шаблонов "
            f"и {split.holdout['category'].nunique()} категорий"
        )

    print(
        f"Синтетика: {len(synthetic)} строк, {synthetic['norm_text'].nunique()} шаблонов; "
        f"источник обучения — {args.train_source}; "
        f"дедупликация обучения — {'выключена' if args.keep_duplicates else 'включена'}"
    )

    summary_rows: list[dict] = []
    fold_rows: list[dict] = []
    details: dict[tuple[str, str], pd.DataFrame] = {}
    dedupe = not args.keep_duplicates

    raw = load_original_raw() if args.scope == "presentation" else None
    if raw is not None:
        print(
            f"Презентационные замеры: очищенная выгрузка {len(original)} строк, "
            f"сырая {len(raw)} строк"
        )

    for target in args.targets:
        print(f"\n=== {target} ===")
        for model_name in models:
            detail_frame: pd.DataFrame | None = None

            if "cv" in protocols:
                oof, model_fold_rows = run_cv(
                    folds,
                    target,
                    model_name,
                    args.train_source,
                    synthetic,
                    text_column,
                    args.seed,
                    dedupe,
                )
                fold_rows.extend(model_fold_rows)
                summary_rows.append(metrics_row(target, model_name, "cv", "templates", oof))
                detail_frame = oof

                if raw is not None:
                    summary_rows.append(metrics_row(target, model_name, "cleaned", "rows", oof))
                    expanded = expand_predictions(oof, raw)
                    expanded = expanded.rename(columns={target: "true"})
                    summary_rows.append(metrics_row(target, model_name, "raw", "rows", expanded))

            if "holdout" in protocols:
                holdout_pred = run_holdout(
                    split,
                    target,
                    model_name,
                    args.train_source,
                    synthetic,
                    text_column,
                    args.seed,
                    dedupe,
                )
                for eval_set, predicted in holdout_pred.items():
                    summary_rows.append(
                        metrics_row(target, model_name, eval_set, "templates", predicted)
                    )
                if detail_frame is None:
                    detail_frame = holdout_pred["holdout"]

            assert detail_frame is not None, "протокол не дал ни одной выборки"
            details[(target, model_name)] = detail_frame

            row = next(
                item
                for item in reversed(summary_rows)
                if item["model"] == model_name
                and item["target"] == target
                and item["eval_set"] == primary
                and item["unit"] == "templates"
            )
            print(f"  {model_name:<7} {primary}: шаблоны {row['macro_f1']:.4f}")

    if args.extra_eval:
        extra = load_synthetic_test()
        print(f"\nДополнительная оценка: synthetic_test, {len(extra)} строк")
        full_train = original if "cv" in protocols else split.train
        for target in args.targets:
            for model_name in models:
                train = build_train(
                    args.train_source,
                    full_train,
                    synthetic,
                    target=target,
                    dedupe=dedupe,
                )
                pipeline = build_pipeline(model_name, args.seed)
                pipeline.fit(train[text_column].to_numpy(), train[target].to_numpy())
                predicted = predict_frame(pipeline, extra, target, text_column)
                summary_rows.append(
                    metrics_row(target, model_name, "synthetic_test", "templates", predicted)
                )

    summary = pd.DataFrame(summary_rows)
    if fold_rows:
        folds_frame = pd.DataFrame(fold_rows)
        summary["macro_f1_std"] = summary.apply(
            lambda row: (
                float(
                    folds_frame.loc[
                        (folds_frame["model"] == row["model"])
                        & (folds_frame["target"] == row["target"]),
                        "macro_f1",
                    ].std()
                )
                if row["eval_set"] == "cv"
                else float("nan")
            ),
            axis=1,
        )
        folds_frame.to_csv(out_dir / "baseline_folds.csv", index=False)

    summary.to_csv(out_dir / "baseline_summary.csv", index=False)

    preference = {"logreg": 0, "svc": 1, "nb": 2, "dummy": 3}
    best_models: dict[str, str] = {}
    for target in args.targets:
        candidates = summary[
            (summary["target"] == target)
            & (summary["eval_set"] == primary)
            & (summary["unit"] == "templates")
        ].copy()
        candidates["order"] = candidates["model"].map(preference)
        candidates = candidates.sort_values(["macro_f1", "order"], ascending=[False, True])
        best_models[target] = str(candidates.iloc[0]["model"])

    holdout_frame = split.holdout
    for target in args.targets:
        model_name = best_models[target]
        detail = details[(target, model_name)]

        # отчёты и ошибки — на уровне шаблонов: 41 строка читается, 844 нет
        templates = dedupe_templates(detail)
        labels = sorted(templates["true"].unique())

        report = per_class_table(templates["true"], templates["pred"], labels=labels)
        report.to_csv(out_dir / f"baseline_report_{target}.csv")

        matrix = confusion_table(templates["true"], templates["pred"])
        matrix.to_csv(out_dir / f"baseline_confusion_{target}.csv")
        plot_confusion(
            matrix,
            out_dir / f"baseline_confusion_{target}.png",
            f"Матрица ошибок: {target} ({model_name}, протокол {primary}, шаблоны)",
        )

        top_confusions(templates["true"], templates["pred"]).to_csv(
            out_dir / f"baseline_confusions_{target}.csv",
            index=False,
        )

        copies = detail.groupby("norm_text").size()
        errors = templates.loc[templates["true"] != templates["pred"]].copy()
        errors["count"] = errors["norm_text"].map(copies).astype(int)
        errors = errors.sort_values("count", ascending=False)
        errors.to_csv(out_dir / f"baseline_errors_{target}.csv", index=False)

        predictions = detail.copy()
        predictions["model"] = model_name
        predictions.to_csv(out_dir / f"baseline_predictions_{target}.csv", index=False)

    meta = [
        f"- Режим замера: `{args.scope}`"
        + (
            " (основная метрика — шаблоны; cleaned/raw — только для презентации)."
            if args.scope == "presentation"
            else " (только уникальные шаблоны)."
        ),
        f"- Протокол: `{args.protocol}` (детальные отчёты — `{primary}`, на уровне шаблонов).",
        f"- Обучение: `{args.train_source}`, синтетика {len(synthetic)} строк, seed = {args.seed}.",
        f"- Дедупликация обучения: {'выключена' if args.keep_duplicates else 'включена'}.",
        f"- Очищенный исходный датасет: {len(original)} строк, "
        f"{original['norm_text'].nunique()} шаблонов.",
        f"- Нормализация PII: {'выключена' if args.raw_text else 'включена'}.",
        "- Признаки: только текст, без CRM-контекста.",
    ]
    if folds:
        meta.append(f"- Кросс-валидация: {len(folds)} фолдов по шаблонам, OOF на всех строках.")
    if raw is not None:
        meta.append(
            f"- Презентация: `cleaned` — {len(original)} строк, `raw` — {len(raw)} строк. "
            "Интервал на этих уровнях фиктивно узкий: это те же предсказания шаблонов, "
            "размноженные по частоте копий."
        )
    if "holdout" in protocols:
        meta.append(
            f"- Holdout GPB-78: train {len(split.train)} / val {len(split.val)} / "
            f"test {len(split.test)}; в отложенной части {holdout_frame['norm_text'].nunique()} "
            f"шаблонов и {holdout_frame['category'].nunique()} категорий из "
            f"{original['category'].nunique()}."
        )

    write_summary_markdown(
        out_dir / "baseline_summary.md",
        summary,
        best_models,
        primary,
        meta,
    )

    print(f"\n=== macro-F1 на шаблонах: протокол {primary} ===")
    headline = summary[(summary["eval_set"] == primary) & (summary["unit"] == "templates")].pivot(
        index="model", columns="target", values="macro_f1"
    )
    print(headline.round(4).to_string())

    if raw is not None:
        print("\n=== презентация: macro-F1 на строках (категория) ===")
        presentation = summary[
            (summary["target"] == "category") & (summary["unit"] == "rows")
        ].pivot(index="model", columns="eval_set", values="macro_f1")
        print(presentation.round(4).to_string())

    print("\n=== Ошибки по классам категорий (шаблоны) ===")
    model_name = best_models["category"]
    detail = details[("category", model_name)]
    templates = dedupe_templates(detail)
    labels = sorted(templates["true"].unique())
    report = per_class_table(templates["true"], templates["pred"], labels=labels)
    print(report[["precision", "recall", "f1-score", "support"]].round(3).to_string())
    print(f"Модель: {model_name}, шаблонов: {len(templates)}, строк: {len(detail)}")

    pairs = top_confusions(templates["true"], templates["pred"], limit=5)
    print("\nСамые частые путаницы категорий (шаблонов):")
    if pairs.empty:
        print("  ошибок нет")
    else:
        for _, row in pairs.iterrows():
            print(f"  {row['true']} -> {row['pred']}: {int(row['count'])}")

    print(f"\nРезультаты сохранены в {out_dir}")


if __name__ == "__main__":
    main()
