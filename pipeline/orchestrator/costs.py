from collections.abc import Generator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from decimal import Decimal

from pydantic import JsonValue


@dataclass(frozen=True)
class ExternalUsage:
    prompt_tokens: int | None
    completion_tokens: int | None
    cost: Decimal | None


_external_costs: ContextVar[list[ExternalUsage] | None] = ContextVar("external_costs", default=None)


@contextmanager
def capture_external_costs() -> Generator[list[ExternalUsage]]:
    costs: list[ExternalUsage] = []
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
    if input_tokens is not None and input_tokens < 0:
        input_tokens = None
    if output_tokens is not None and output_tokens < 0:
        output_tokens = None
    charge = None
    if (
        input_tokens is not None
        and output_tokens is not None
        and input_rub_per_million is not None
        and output_rub_per_million is not None
        and input_rub_per_million.is_finite()
        and output_rub_per_million.is_finite()
        and input_rub_per_million >= 0
        and output_rub_per_million >= 0
    ):
        charge = (
            input_tokens * input_rub_per_million + output_tokens * output_rub_per_million
        ) / 1_000_000
    costs.append(ExternalUsage(input_tokens, output_tokens, charge))


def external_cost_details(costs: list[ExternalUsage]) -> dict[str, JsonValue]:
    known_cost = sum((call.cost for call in costs if call.cost is not None), Decimal(0))
    if not costs:
        status = "no_external_calls"
    elif any(call.cost is None for call in costs):
        status = "unknown"
    else:
        status = "calculated_from_usage"
    return {
        "cost_rub": None if status == "unknown" else float(known_cost),
        "cost_scope": "external_calls_only",
        "cost_status": status,
        "external_call_count": len(costs),
        "prompt_tokens": None
        if any(call.prompt_tokens is None for call in costs)
        else sum(call.prompt_tokens or 0 for call in costs),
        "completion_tokens": None
        if any(call.completion_tokens is None for call in costs)
        else sum(call.completion_tokens or 0 for call in costs),
    }
