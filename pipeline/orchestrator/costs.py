from collections.abc import Generator
from contextlib import contextmanager
from contextvars import ContextVar
from decimal import Decimal

from pydantic import JsonValue

_external_costs: ContextVar[list[Decimal | None] | None] = ContextVar(
    "external_costs", default=None
)


@contextmanager
def capture_external_costs() -> Generator[list[Decimal | None]]:
    costs: list[Decimal | None] = []
    token = _external_costs.set(costs)
    try:
        yield costs
    finally:
        _external_costs.reset(token)


def record_external_token_usage(
    *,
    input_tokens: int | None,
    output_tokens: int | None,
    input_rub_per_million: Decimal | None,
    output_rub_per_million: Decimal | None,
) -> None:
    """Call once per billed provider attempt, including failures and retries."""
    costs = _external_costs.get()
    if costs is None:
        return
    if (
        input_tokens is None
        or output_tokens is None
        or input_rub_per_million is None
        or output_rub_per_million is None
        or input_tokens < 0
        or output_tokens < 0
        or not input_rub_per_million.is_finite()
        or not output_rub_per_million.is_finite()
        or input_rub_per_million < 0
        or output_rub_per_million < 0
    ):
        costs.append(None)
        return
    costs.append(
        (input_tokens * input_rub_per_million + output_tokens * output_rub_per_million) / 1_000_000
    )


def external_cost_details(costs: list[Decimal | None]) -> dict[str, JsonValue]:
    known_cost = sum((cost for cost in costs if cost is not None), Decimal(0))
    if not costs:
        status = "no_external_calls"
    elif None in costs:
        status = "unknown"
    else:
        status = "calculated_from_usage"
    return {
        "cost_rub": None if status == "unknown" else float(known_cost),
        "cost_scope": "external_calls_only",
        "cost_status": status,
        "external_call_count": len(costs),
    }
