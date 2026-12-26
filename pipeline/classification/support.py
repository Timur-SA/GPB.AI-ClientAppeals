"""Additional synthetic training data for support procedures and contrastive domains."""

import json
from pathlib import Path

import pandas as pd
from pipeline.evaluation.text import normalize_text

SUPPORT = Path(__file__).with_name("support.json")


def support_examples() -> pd.DataFrame:
    rows = pd.DataFrame(json.loads(SUPPORT.read_text(encoding="utf-8")))
    rows["norm_text"] = rows.text.map(normalize_text)
    if rows.norm_text.duplicated().any():
        raise ValueError("Repeated support training example")
    return rows
