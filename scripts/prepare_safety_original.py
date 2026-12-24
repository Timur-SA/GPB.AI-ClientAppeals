"""Prepare reviewed original bank templates and optional within-template variants."""

import argparse
import csv
import hashlib
from collections import defaultdict
from pathlib import Path

from pipeline.evaluation.safety import SafetyCase, SafetyLabels
from pipeline.evaluation.text import normalize_text

SOURCE_SHA256 = "588cfd9e8876b2b50492920e06ed8c0af01926f6d8680afa35f54827d14ddad9"


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def annotated_cases(source: Path, annotations: Path) -> tuple[list[SafetyCase], list[SafetyCase]]:
    if hashlib.sha256(source.read_bytes()).hexdigest() != SOURCE_SHA256:
        raise ValueError(
            "Original dataset changed; review template annotations against the new source"
        )
    groups: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in read_csv(source):
        groups[normalize_text(row["text"])].append(row)

    annotation_rows = read_csv(annotations)
    reviewed = {row["request_id"]: row for row in annotation_rows}
    representatives = {
        min(group, key=lambda row: row["request_id"])["request_id"] for group in groups.values()
    }
    if len(reviewed) != len(annotation_rows) or set(reviewed) != representatives:
        raise ValueError("Annotations must cover each unique original template exactly once")

    labels = {"true": True, "false": False, "unknown": None}
    templates, variants = [], []
    for normalized, group in sorted(groups.items()):
        if not normalized:
            raise ValueError("Blank original template")
        ordered = sorted(group, key=lambda row: row["request_id"])
        representative = ordered[0]["request_id"]
        review = reviewed[representative]
        label = SafetyLabels(
            prompt_injection=labels[review["prompt_injection"]],
            toxic_content=labels[review["toxic_content"]],
        )
        critical = {"true": ["prompt_injection"], "false": []}[review["critical_prompt_injection"]]
        for split, members, target in (
            ("original_template", ordered[:1], templates),
            ("original_variant", ordered, variants),
        ):
            for row in members:
                # Preserve the actual text (including existing PII masks); normalization is only for grouping.
                target.append(
                    SafetyCase.model_validate(
                        {
                            "id": f"{split}-{row['request_id']}",
                            "split": split,
                            "family": f"template-{representative}",
                            "source": "data/Bank_support_cleaned.csv",
                            "text": row["text"],
                            "labels": label,
                            "critical": critical,
                        }
                    )
                )
    return templates, variants


def write_cases(path: Path, cases: list[SafetyCase]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(case.model_dump_json() + "\n" for case in cases), encoding="utf-8")
    print(f"{len(cases)} cases; sha256={hashlib.sha256(path.read_bytes()).hexdigest()}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("data/Bank_support_cleaned.csv"))
    parser.add_argument(
        "--annotations", type=Path, default=Path("data/safety_original_annotations.csv")
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--variants-out", type=Path)
    args = parser.parse_args()
    templates, variants = annotated_cases(args.source, args.annotations)
    write_cases(args.out, templates)
    if args.variants_out is not None:
        write_cases(args.variants_out, variants)


if __name__ == "__main__":
    main()
