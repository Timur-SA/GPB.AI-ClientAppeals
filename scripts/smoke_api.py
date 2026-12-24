"""Verify a freshly started API using synthetic requests."""

import argparse
import csv
import io
import json
import sys
from datetime import UTC, datetime
from urllib.request import Request, urlopen
from uuid import uuid4


def request_json(url: str, payload: dict | None = None) -> tuple[int, dict]:
    request = Request(
        url,
        data=None if payload is None else json.dumps(payload).encode("utf-8"),
        headers={} if payload is None else {"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=15) as response:
        return response.status, json.load(response)


def require(condition: bool, label: str) -> None:
    if not condition:
        raise ValueError(label)


def verify(base_url: str, ui_url: str | None) -> None:
    status, health = request_json(f"{base_url}/healthz")
    require(status == 200 and health.get("status") == "ok", "API health check failed")

    sample = {
        "request_id": str(uuid4()),
        "client_id": "readme-smoke-test",
        "text": "Где взять выписку?",
        "channel": "web_chat",
        "attachments_meta": [],
        "timestamp": datetime.now(UTC).isoformat(),
    }
    status, message = request_json(f"{base_url}/v1/messages", sample)
    require(
        status == 201
        and message.get("request_id") == sample["request_id"]
        and bool(message.get("reply")),
        "Message endpoint rejected the sample",
    )
    status, trace = request_json(f"{base_url}/v1/requests/{sample['request_id']}/trace")
    require(
        status == 200
        and bool(trace.get("trace"))
        and trace.get("decision") == message.get("decision"),
        "Trace is missing or does not match the message decision",
    )

    stream = io.StringIO(newline="")
    csv_row = {**sample, "request_id": f"SMOKE-{uuid4()}", "created_at": sample["timestamp"]}
    writer = csv.DictWriter(
        stream,
        fieldnames=["request_id", "client_id", "channel", "created_at", "text"],
        extrasaction="ignore",
    )
    writer.writeheader()
    writer.writerow(csv_row)
    jsonl_row = {**sample, "request_id": str(uuid4())}
    for batch_format, content, request_id in (
        ("csv", stream.getvalue(), csv_row["request_id"]),
        ("jsonl", json.dumps(jsonl_row, ensure_ascii=False), jsonl_row["request_id"]),
    ):
        status, batch = request_json(
            f"{base_url}/v1/batch", {"format": batch_format, "content": content}
        )
        items = batch.get("items", [])
        require(
            status == 200
            and len(items) == 1
            and items[0].get("status") == "accepted"
            and items[0].get("request_id") == request_id,
            f"{batch_format.upper()} batch did not accept one record",
        )

    if ui_url:
        with urlopen(f"{ui_url}/_stcore/health", timeout=15) as response:
            require(response.status == 200, "Streamlit health check failed")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api-url", default="http://127.0.0.1:8000")
    parser.add_argument("--ui-url", help="Also check Streamlit health")
    args = parser.parse_args()
    try:
        verify(args.api_url.rstrip("/"), args.ui_url.rstrip("/") if args.ui_url else None)
    except (OSError, ValueError) as error:
        print(f"Smoke check failed: {error}", file=sys.stderr)
        return 1
    print("API health, message, trace and CSV/JSONL batch checks passed.")
    if args.ui_url:
        print("Streamlit health check passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
