"""Validate the organizer export before dropping unlabelled rows or deduplicating."""

import csv
from collections import Counter
from pathlib import Path

RAW_DATASET = Path(__file__).resolve().parents[2] / "data/bank_support_dataset.csv"
EXPECTED_IDS = frozenset(f"REQ-{number}" for number in range(100001, 102001))
EXPECTED_HUMAN = 1806


def validate_dataset(path: Path = RAW_DATASET) -> dict[str, int]:
    with Path(path).open(encoding="utf-8-sig", newline="") as source:
        rows = list(csv.DictReader(source))
    counts = Counter(row.get("request_id", "") for row in rows)
    missing = sorted(EXPECTED_IDS - counts.keys())
    unexpected = sorted(counts.keys() - EXPECTED_IDS)
    duplicates = sorted(key for key, count in counts.items() if count > 1)
    human = sum(row.get("label_source") == "human" for row in rows)
    problems = []
    for label, values in (
        ("missing", missing),
        ("unexpected", unexpected),
        ("duplicates", duplicates),
    ):
        if values:
            problems.append(f"{label} IDs: {', '.join(values)}")
    if human != EXPECTED_HUMAN:
        problems.append(f"human rows: {human}, expected {EXPECTED_HUMAN}")
    if problems:
        raise ValueError(f"{path}: dataset integrity failed; {'; '.join(problems)}")
    return {"rows": len(rows), "unique_ids": len(counts), "human": human}
