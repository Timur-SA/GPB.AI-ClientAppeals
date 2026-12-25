"""Подготовить доверенные профили и прогнать датасет через POST /v1/batch."""

import argparse
import csv
import json
import sys
from collections.abc import Iterable, Iterator
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from pipeline.agent_intake.batch import MAX_BATCH_CHARACTERS, MAX_BATCH_RECORDS

INPUT_COLUMNS = ("request_id", "client_id", "channel", "created_at", "text")
PROFILE_COLUMNS = ("request_id", "client_id", "client_segment", "active_products", "tenure_months")
OUTPUT_COLUMNS = (
    "request_id",
    "category",
    "subcategory",
    "complexity",
    "priority",
    "resolution_type",
    "decision",
    "escalation_reason",
    "operator_reply",
)


def read_dataset(path: Path, expected_count: int) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not (set(INPUT_COLUMNS) | set(PROFILE_COLUMNS)).issubset(reader.fieldnames or ()):
            raise ValueError("CSV lacks required input/profile columns")
        rows = list(reader)
    if any(row.get(name) is None for row in rows for name in (*INPUT_COLUMNS, *PROFILE_COLUMNS)):
        raise ValueError("CSV has an incomplete row")
    ids = {row["request_id"] for row in rows}
    if any(not identifier or identifier != identifier.strip() for identifier in ids):
        raise ValueError("Each row requires a non-blank request_id without surrounding spaces")
    if len(ids) != len(rows):
        raise ValueError("Duplicate request_id in input")
    if expected_count == 2000:
        expected = {f"REQ-{number}" for number in range(100001, 102001)}
        if ids != expected:
            missing = ", ".join(sorted(expected - ids)[:8]) or "none"
            raise ValueError(f"Expected 2000 official IDs, found {len(ids)}. Missing: {missing}")
    elif len(ids) != expected_count:
        raise ValueError(f"Expected {expected_count} IDs, found {len(ids)}")
    return rows


def batches(rows: Iterable[dict[str, str]]) -> Iterator[tuple[list[dict[str, str]], str]]:
    current: list[dict[str, str]] = []
    lines: list[str] = []
    length = 0
    for row in rows:
        line = json.dumps({name: row[name] for name in INPUT_COLUMNS}, separators=(",", ":"))
        if len(line) > MAX_BATCH_CHARACTERS:
            raise ValueError(f"Request {row['request_id']} exceeds the batch character limit")
        if lines and (
            len(lines) >= MAX_BATCH_RECORDS or length + 1 + len(line) > MAX_BATCH_CHARACTERS
        ):
            yield current, "\n".join(lines)
            current, lines, length = [], [], 0
        length += len(line) + bool(lines)
        current.append(row)
        lines.append(line)
    if current:
        yield current, "\n".join(lines)


def run_batch(rows: list[dict[str, str]], api_url: str, timeout: float) -> Iterator[dict[str, str]]:
    for group, content in batches(rows):
        request = Request(
            f"{api_url.rstrip('/')}/v1/batch",
            data=json.dumps({"format": "jsonl", "content": content}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        try:
            with urlopen(request, timeout=timeout) as response:
                body = json.load(response)
        except HTTPError as error:
            raise RuntimeError(
                f"Batch returned HTTP {error.code} at {group[0]['request_id']}"
            ) from None
        items = body.get("items") if isinstance(body, dict) else None
        if not isinstance(items, list) or len(items) != len(group):
            raise RuntimeError("API did not return one prediction per input ID")
        for source, item in zip(group, items, strict=True):
            request_id = source["request_id"]
            if not isinstance(item, dict) or item.get("request_id") != request_id:
                raise RuntimeError(f"Batch response ID mismatch at {request_id}")
            if item.get("status") != "accepted":
                raise RuntimeError(f"API rejected {request_id}: {item.get('error', 'unknown')}")
            decision = item.get("decision")
            if decision not in {"auto", "l2", "escalated", "clarify"}:
                raise RuntimeError(f"Unexpected decision for {request_id}")
            if (
                source["client_segment"].strip().lower() in {"private", "premium"}
                and decision == "auto"
            ):
                raise RuntimeError(f"VIP record {request_id} was routed to auto")
            yield {
                "request_id": request_id,
                "category": item.get("category") or "",
                "subcategory": item.get("subcategory") or "",
                "complexity": item.get("complexity") or "",
                "priority": item.get("priority") or "",
                "resolution_type": "l2" if decision == "clarify" else decision,
                "decision": decision,
                "ticket_status": item.get("ticket_status") or "",
                "delivery_status": item.get("delivery_status") or "",
                "escalation_reason": item.get("escalation_reason") or "",
                "operator_reply": item.get("reply") or "",
            }


def write_csv(path: Path, columns: tuple[str, ...], rows: Iterable[dict[str, str]]) -> None:
    temp: Path | None = None
    try:
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="", dir=path.parent, delete=False
        ) as stream:
            temp = Path(stream.name)
            writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
        temp.replace(path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--api-url", default="http://127.0.0.1:8000")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--profiles-out", type=Path)
    parser.add_argument("--expected-count", type=int, default=2000)
    parser.add_argument("--timeout", type=float, default=1800)
    args = parser.parse_args()
    if not (args.output or args.profiles_out) or args.expected_count < 1:
        parser.error("Provide --output and/or --profiles-out and a positive expected count")
    paths = [path.resolve() for path in (args.dataset, args.profiles_out, args.output) if path]
    if len(paths) != len(set(paths)):
        parser.error("Use separate paths for the input, profiles and predictions")
    try:
        rows = read_dataset(args.dataset, args.expected_count)
        if args.profiles_out:
            write_csv(args.profiles_out, PROFILE_COLUMNS, rows)
        if args.output:
            write_csv(args.output, OUTPUT_COLUMNS, run_batch(rows, args.api_url, args.timeout))
    except (OSError, RuntimeError, ValueError) as error:
        print(error, file=sys.stderr)
        return 1
    print(f"Processed {len(rows)} unique request IDs")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
