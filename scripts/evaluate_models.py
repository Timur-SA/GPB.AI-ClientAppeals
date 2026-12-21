import re
import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GroupKFold

project_dir = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(project_dir))

p = project_dir / "data"
out = project_dir / "results"

out.mkdir(exist_ok=True)

# 1. Загрузка данных

from pipeline.evaluation.integrity import validate_dataset

validate_dataset(p / "bank_support_dataset.csv")

df = pd.read_csv(p / "bank_support_dataset.csv")

synthetic = pd.read_csv(
    p / "synthetic_test.csv"
)

original = df[
    df["label_source"] == "human"
].copy().reset_index(drop=True)

targets = [
    "category",
    "subcategory",
    "complexity",
    "priority"
]

# 2. Нормализация шаблонов

def normalize(t):

    t = t.lower()

    t = re.sub(r"\*{2,}\s*\d{4}\b", "CARD", t)

    t = re.sub(
        r"(?:\+7|8)[ -]?\(?\d{3}\)?[ -]?\d{3}[ -]?\d{2}[ -]?\d{2}\b",
        "PHONE", t
    )

    t = re.sub(
        r"[\w.+-]+@[\w.-]+\.\w+",
        "EMAIL", t
    )

    t = re.sub(
        r"\b\d{2}\.\d{2}\.\d{4}\b",
        "DATE", t
    )

    t = re.sub(
        r"\d+(?:[ \u00a0]\d{3})*(?:[.,]\d+)?\s*₽",
        "SUM", t
    )

    t = re.sub(r"\b\d{5}CARD\b", "ACCOUNT", t)

    return t

original["template_text"] = (
    original["text"].apply(normalize)
)

original["template_id"] = pd.factorize(
    original["template_text"]
)[0]

templates = original.drop_duplicates(
    subset="template_id"
).copy()

# 3. Проверка выборок

datasets = {
    "Original": original,
    "Templates": templates,
    "Synthetic test": synthetic
}

for name, data in datasets.items():

    print("\nДатасет:", name)
    print("Количество строк:", len(data))

    print("Количество классов:")

    for c in targets:
        print(c, ":", data[c].nunique())

    print("Пропуски в разметке:")
    print(data[targets].isna().sum())

    assert data[targets].notna().all().all()
    assert data["request_id"].is_unique

# 4. Проверка согласованности шаблонов

for c in targets:

    conflicts = (
        original.groupby("template_id")[c]
        .nunique()
        .gt(1)
        .sum()
    )

    print("Конфликты", c, ":", conflicts)

    assert conflicts == 0

# 5. Групповая кросс-валидация

cv = GroupKFold(n_splits=5)

original["fold"] = -1

for i, (a, b) in enumerate(
    cv.split(
        original,
        groups=original["template_id"]
    )
):

    tr = original.iloc[a]
    te = original.iloc[b]

    original.loc[b, "fold"] = i + 1

    overlap = set(tr["template_id"]) & set(
        te["template_id"]
    )

    missing = set(te["subcategory"]) - set(
        tr["subcategory"]
    )

    print("\nFold:", i + 1)
    print("Train:", len(tr))
    print("Test:", len(te))
    print("Шаблонов Train:", tr["template_id"].nunique())
    print("Шаблонов Test:", te["template_id"].nunique())
    print("Пересечения:", len(overlap))
    print("Незнакомые подкатегории:", sorted(missing))

    assert len(overlap) == 0

assert (original["fold"] > 0).all()

# 6. Сохранение схемы разбиения

original[
    ["request_id", "template_id", "fold"]
].to_csv(
    out / "evaluation_folds.csv",
    index=False
)

print("\nСхема кросс-валидации сохранена!")
# 7. Функция расчёта метрик

def evaluate(data, predictions, name):

    data = data.copy()
    predictions = predictions.copy()

    data["request_id"] = data["request_id"].astype(str)
    predictions["request_id"] = (
        predictions["request_id"].astype(str)
    )

    assert predictions["request_id"].is_unique
    assert data["request_id"].is_unique

    assert set(data["request_id"]) == set(
        predictions["request_id"]
    ), "Идентификаторы не совпадают"

    d = data.merge(
        predictions,
        on="request_id",
        suffixes=("_true", "_pred"),
        validate="one_to_one"
    )

    results = []

    for c in targets:

        y = d[c + "_true"]
        pred = d[c + "_pred"]

        classes = sorted(original[c].unique())

        assert pred.notna().all()

        assert set(pred).issubset(classes), (
            f"Неизвестные метки: {c}"
        )

        results.append({
            "dataset": name,
            "target": c,
            "requests": len(d),
            "accuracy": accuracy_score(y, pred),
            "macro_precision": precision_score(
                y, pred,
                labels=classes,
                average="macro",
                zero_division=0
            ),
            "macro_recall": recall_score(
                y, pred,
                labels=classes,
                average="macro",
                zero_division=0
            ),
            "macro_f1": f1_score(
                y, pred,
                labels=classes,
                average="macro",
                zero_division=0
            )
        })

        report = classification_report(
            y,
            pred,
            labels=classes,
            output_dict=True,
            zero_division=0
        )

        pd.DataFrame(report).T.to_csv(
            out / f"{name}_{c}_report.csv"
        )

        cm = confusion_matrix(
            y,
            pred,
            labels=classes
        )

        pd.DataFrame(
            cm,
            index=classes,
            columns=classes
        ).to_csv(
            out / f"{name}_{c}_confusion.csv"
        )

    return pd.DataFrame(results)


# 8. Оценка на трёх датасетах

def evaluate_all(original_pred, synthetic_pred):

    ids = templates["request_id"].astype(str)

    template_pred = original_pred[
        original_pred["request_id"]
        .astype(str)
        .isin(ids)
    ].copy()

    r1 = evaluate(
        original,
        original_pred,
        "original"
    )

    r2 = evaluate(
        templates,
        template_pred,
        "templates"
    )

    r3 = evaluate(
        synthetic,
        synthetic_pred,
        "synthetic_test"
    )

    r = pd.concat(
        [r1, r2, r3],
        ignore_index=True
    )

    r.to_csv(
        out / "evaluation_all_metrics.csv",
        index=False
    )

    table = r.pivot(
        index=["dataset", "requests"],
        columns="target",
        values="macro_f1"
    ).round(4)

    table.to_csv(
        out / "evaluation_comparison.csv"
    )

    print("\nИтоговая таблица Macro-F1:")
    print(table)

    return r


print("\nФункции оценки подготовлены!")
# 9. Технический тест

def self_test():

    a = original[
        ["request_id"] + targets
    ].copy()

    b = synthetic[
        ["request_id"] + targets
    ].copy()

    r = evaluate(
        original,
        a,
        "selftest_original"
    )

    q = evaluate(
        synthetic,
        b,
        "selftest_synthetic"
    )

    for data in [r, q]:

        for c in [
            "accuracy",
            "macro_precision",
            "macro_recall",
            "macro_f1"
        ]:

            assert (
                data[c].sub(1).abs() < 1e-9
            ).all()

    print("\nТехнический тест пройден!")
    print("Все функции расчёта работают.")


self_test()
import matplotlib.pyplot as plt
import seaborn as sns

# 10. Визуализация результатов

def plot_metrics(r):

    table = r.pivot(
        index="target",
        columns="dataset",
        values="macro_f1"
    )

    ax = table.plot(
        kind="bar",
        figsize=(11, 6)
    )

    for bars in ax.containers:
        ax.bar_label(bars, fmt="%.3f")

    plt.title("Macro-F1 comparison")
    plt.ylabel("Macro-F1")
    plt.xlabel("Target")
    plt.ylim(0, 1.15)
    plt.xticks(rotation=0)
    plt.legend(title="Dataset")
    plt.tight_layout()

    plt.savefig(
        out / "evaluation_macro_f1.png",
        dpi=300
    )

    plt.close()

    # Тепловая карта метрик

    plt.figure(figsize=(9, 5))

    sns.heatmap(
        table,
        annot=True,
        fmt=".3f",
        cmap="RdYlGn",
        vmin=0,
        vmax=1
    )

    plt.title("Classification performance")
    plt.tight_layout()

    plt.savefig(
        out / "evaluation_heatmap.png",
        dpi=300
    )

    plt.close()

    print("Графики метрик сохранены!")


# 11. Загрузка предсказаний модели

a = out / "predictions_original_oof.csv"
b = out / "predictions_synthetic_test.csv"

if a.exists() and b.exists():

    original_pred = pd.read_csv(a)
    synthetic_pred = pd.read_csv(b)

    r = evaluate_all(
        original_pred,
        synthetic_pred
    )

    plot_metrics(r)

else:

    print("\nОжидаются предсказания ML-модели:")
    print(a.name)
    print(b.name)
