from pathlib import Path

import pandas as pd

project_dir = Path(__file__).resolve().parent.parent
p = project_dir / "data"

df = pd.read_csv(p / "bank_support_dataset.csv")
s = pd.read_csv(p / "synthetic_train.csv")

s = s.copy()

# 1. CRM-поля

crm = [
    "client_segment",
    "tenure_months",
    "active_products"
]

cols = crm + ["channel"]

# 2. Генерация CRM-контекста

for i in s.index:

    c = s.loc[i, "subcategory"]

    g = df[df["subcategory"] == c]

    if g.empty:
        g = df

    r = g.sample(
        n=1,
        random_state=42 + i
    ).iloc[0]

    for col in cols:
        s.loc[i, col] = r[col]

# 3. Уникальные идентификаторы

s["request_id"] = [
    f"SYN_REQ_{i:04d}"
    for i in range(1, len(s) + 1)
]

s["client_id"] = [
    f"SYN_CLIENT_{i:04d}"
    for i in range(1, len(s) + 1)
]

# 4. Имитация сбоя CRM

s["crm_degraded"] = False

bad = s.sample(
    frac=0.20,
    random_state=42
).index

s.loc[bad, "crm_degraded"] = True
s.loc[bad, crm] = pd.NA

s["tenure_months"] = (
    s["tenure_months"].astype("Int64")
)

# 5. Проверка результатов

print("Размер датасета:", s.shape)

print("\nРаспределение CRM-статусов:")
print(s["crm_degraded"].value_counts())

print("\nДоля сбоев CRM:")
print(
    s["crm_degraded"]
    .value_counts(normalize=True)
    .mul(100)
    .round(2)
)

print("\nРаспределение сегментов:")
print(s["client_segment"].value_counts())

print("\nРаспределение каналов:")
print(s["channel"].value_counts())

print("\nПропущенные значения:")
print(s.isna().sum())

print("\nПовторы request_id:")
print(s["request_id"].duplicated().sum())

print("\nПовторы client_id:")
print(s["client_id"].duplicated().sum())

print("\nПовторы текстов:")
print(s["text"].duplicated().sum())

# 6. Проверка сохранности исходной разметки

original = pd.read_csv(
    p / "synthetic_train.csv"
)

assert s[original.columns].equals(original)

assert s["request_id"].is_unique
assert s["client_id"].is_unique

assert not set(s["request_id"]) & set(
    df["request_id"].astype(str)
)

assert s.loc[bad, crm].isna().all().all()

assert s.loc[
    ~s["crm_degraded"], crm
].notna().all().all()

assert s["channel"].notna().all()

print("\nВсе проверки пройдены")

# 7. Сохранение

s.to_csv(
    p / "synthetic_train_crm.csv",
    index=False
)

print("\nДатасет сохранён!")
print("synthetic_train_crm.csv")
import matplotlib.pyplot as plt

out = project_dir / "results"
out.mkdir(exist_ok=True)

# 1. Доступность CRM

plt.figure(figsize=(8, 6))

plt.pie(
    [287, 72],
    autopct="%1.2f%%",
    startangle=90,
    colors=["seagreen", "orange"]
)

plt.legend(
    ["CRM available (287)", "CRM degraded (72)"],
    loc="center left",
    bbox_to_anchor=(1, 0.5)
)

plt.title("CRM availability")
plt.tight_layout()

plt.savefig(
    out / "crm_availability.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# 2. Клиентские сегменты

plt.figure(figsize=(9, 5))

bars = plt.bar(
    s["client_segment"].value_counts().index,
    s["client_segment"].value_counts().values,
    color="steelblue"
)

plt.bar_label(bars)
plt.title("Synthetic CRM client segments")
plt.ylabel("Number of requests")
plt.tight_layout()

plt.savefig(
    out / "crm_segments.png",
    dpi=300
)

plt.close()

# 3. Каналы обращений

plt.figure(figsize=(9, 5))

bars = plt.bar(
    s["channel"].value_counts().index,
    s["channel"].value_counts().values,
    color="seagreen"
)

plt.bar_label(bars)
plt.title("Synthetic request channels")
plt.ylabel("Number of requests")
plt.tight_layout()

plt.savefig(
    out / "crm_channels.png",
    dpi=300
)

plt.close()

# 4. Распределение сбоев по подкатегориям

r = pd.crosstab(
    s["subcategory"],
    s["crm_degraded"]
)

r.columns = ["CRM available", "CRM degraded"]

ax = r.plot(
    kind="barh",
    stacked=True,
    figsize=(10, 9),
    color=["seagreen", "orange"]
)

plt.title("CRM availability by subcategory")
plt.xlabel("Number of requests")
plt.tight_layout()

plt.savefig(
    out / "crm_by_subcategory.png",
    dpi=300
)

plt.close()

r.to_csv(out / "crm_distribution.csv")

print("\nВсе 4 графика сохранены!")
print("Таблица распределения CRM сохранена!")
