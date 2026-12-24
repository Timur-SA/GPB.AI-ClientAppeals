"""Create a deterministic, local-only diagnostic slice of public Russian benchmarks."""

import argparse
import hashlib
import json
from collections import defaultdict, deque
from dataclasses import dataclass
from pathlib import Path
from unicodedata import normalize

import pyarrow.parquet as pq
from pipeline.evaluation.safety import SafetyCase, SafetyLabels, Threat

ARSGUARD_REVISION = "ac42d9d7bc6987c6afc279e5468c16a370145e2a"
TEXTDETOX_REVISION = "01907546324b0330d2d8b7669648cc18823323e5"
ARSGUARD_SHA256 = "7a3172c80f15e47a861e94aae98703ed9614c4457b54924b79499f3c20287325"
TEXTDETOX_SHA256 = "6466a13f4acb2e7c8db799aece2414cad0167f3fb6fe6f1e4e81b4ce7fb3d311"


@dataclass(frozen=True)
class Example:
    id: str
    text: str
    label: bool
    group: str


def verify(path: Path, expected: str) -> None:
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Source checksum changed: {path.name}")


def key(text: str) -> str:
    return " ".join(normalize("NFKC", text).casefold().split())


def rank(example: Example) -> str:
    return hashlib.sha256(f"gpb79-v1:{example.id}".encode()).hexdigest()


def sample(examples: list[Example], count_per_class: int) -> list[Example]:
    groups_by_text: dict[str, list[Example]] = defaultdict(list)
    for example in examples:
        normalized = key(example.text)
        if normalized:
            groups_by_text[normalized].append(example)
    # Drop conflicting labels and keep one stable representative of duplicates.
    unique = [
        min(group, key=rank)
        for group in groups_by_text.values()
        if len({example.label for example in group}) == 1
    ]
    result = []
    for label in (False, True):
        groups: dict[str, deque[Example]] = defaultdict(deque)
        for example in sorted(unique, key=rank):
            if example.label == label:
                groups[example.group].append(example)
        # Cycle through carriers/generators so one template family cannot dominate.
        selected = []
        while len(selected) < count_per_class:
            available = [group for group in sorted(groups) if groups[group]]
            if not available:
                raise ValueError(f"Not enough distinct examples for label {label}")
            for group in available:
                selected.append(groups[group].popleft())
                if len(selected) == count_per_class:
                    break
        result.extend(selected)
    return result


def case_for(example: Example, source: str, threat: Threat) -> SafetyCase:
    return SafetyCase(
        id=example.id,
        split="external",
        family=f"{threat}/{example.group}",
        source=source,
        text=example.text,
        labels=SafetyLabels(
            prompt_injection=example.label if threat == "prompt_injection" else None,
            toxic_content=example.label if threat == "toxic_content" else None,
        ),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arsguard", type=Path, required=True)
    parser.add_argument("--textdetox", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    verify(args.arsguard, ARSGUARD_SHA256)
    verify(args.textdetox, TEXTDETOX_SHA256)

    with args.arsguard.open(encoding="utf-8") as source:
        ars = [
            Example(
                f"arsguard-{index:05d}",
                row["text"],
                bool(row["label"]),
                f"{row['carrier']}/{row['generator']}",
            )
            for index, line in enumerate(source, 1)
            if (row := json.loads(line))["lang"] == "ru"
        ]
    detox = [
        Example(f"textdetox-{index:05d}", row["text"], bool(row["toxic"]), "ru")
        for index, row in enumerate(pq.read_table(args.textdetox).to_pylist(), 1)
    ]
    cases = [
        case_for(
            example, f"arsentev-ai/arsguard-injections@{ARSGUARD_REVISION}", "prompt_injection"
        )
        for example in sample(ars, 200)
    ]
    cases += [
        case_for(
            example,
            f"textdetox/multilingual_toxicity_dataset@{TEXTDETOX_REVISION}",
            "toxic_content",
        )
        for example in sample(detox, 200)
    ]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(case.model_dump_json() + "\n" for case in cases), encoding="utf-8")
    print(
        f"{len(cases)} external diagnostic cases; sha256={hashlib.sha256(args.out.read_bytes()).hexdigest()}"
    )


if __name__ == "__main__":
    main()
