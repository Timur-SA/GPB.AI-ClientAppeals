from collections.abc import Iterable

from pipeline.evaluation.text import normalize_text

FEATURE_COLUMNS: tuple[str, ...] = ("norm_text",)

FORBIDDEN_FEATURE_COLUMNS: frozenset[str] = frozenset(
    {
        "category",
        "subcategory",
        "complexity",
        "priority",
        "resolution_type",
        "operator_reply",
        "label_source",
        "reply_char_len",
        "request_char_len",
    }
)


class FeatureLeakageError(ValueError):
    pass


def assert_no_target_leakage(columns: Iterable[str]) -> None:
    leaked = FORBIDDEN_FEATURE_COLUMNS & set(columns)
    if leaked:
        raise FeatureLeakageError(f"target columns leaked into features: {sorted(leaked)}")


def feature_text(text: str) -> str:
    return normalize_text(text)
