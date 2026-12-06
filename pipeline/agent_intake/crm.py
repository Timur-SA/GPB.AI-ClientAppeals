"""Mock CRM client with bounded retries and a process-local circuit breaker."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime

from pipeline.DataModels import (
    CRMClientContext,
    CRMOpenTicket,
    CRMRecentAppeal,
    ClientSegment,
)


class CircuitOpenError(RuntimeError):
    """Raised when the CRM circuit is open or a recovery probe is running."""


@dataclass(frozen=True)
class RetryPolicy:
    max_attempts: int = 3
    initial_backoff_seconds: float = 0.05
    max_backoff_seconds: float = 0.2


class CircuitBreaker:
    def __init__(
        self,
        failure_threshold: int = 3,
        reset_timeout_seconds: float = 10.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.failure_threshold = failure_threshold
        self.reset_timeout_seconds = reset_timeout_seconds
        self._clock = clock
        self._lock = threading.Lock()
        self._failures = 0
        self._opened_at: float | None = None
        self._probe_in_flight = False

    def before_call(self) -> None:
        with self._lock:
            if self._opened_at is None:
                return
            if self._clock() - self._opened_at < self.reset_timeout_seconds:
                raise CircuitOpenError("CRM circuit is open")
            if self._probe_in_flight:
                raise CircuitOpenError("CRM recovery probe is already in progress")
            self._probe_in_flight = True

    def record_success(self) -> None:
        with self._lock:
            self._failures = 0
            self._opened_at = None
            self._probe_in_flight = False

    def record_failure(self) -> None:
        with self._lock:
            self._failures += 1
            self._probe_in_flight = False
            if self._failures >= self.failure_threshold:
                self._opened_at = self._clock()


class MockCRM:
    """Deterministic local CRM fixture. Replace ``fetcher`` at integration time."""

    def __init__(
        self,
        fetcher: Callable[[str], CRMClientContext] | None = None,
        *,
        retry_policy: RetryPolicy | None = None,
        circuit_breaker: CircuitBreaker | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._fetcher = fetcher or self._mock_fetch
        self.retry_policy = retry_policy or RetryPolicy()
        self.circuit_breaker = circuit_breaker or CircuitBreaker()
        self._sleep = sleep

    @staticmethod
    def _mock_fetch(client_id: str) -> CRMClientContext:
        if client_id == "demo-premium":
            segment = ClientSegment.PREMIUM
            products = ["cards", "deposits", "premium_service"]
        elif client_id == "demo-private":
            segment = ClientSegment.PRIVATE
            products = ["accounts", "investments", "private_service"]
        elif client_id == "demo-sme":
            segment = ClientSegment.SME
            products = ["business_account", "business_card"]
        else:
            segment = ClientSegment.MASS
            products = ["cards", "accounts"]

        return CRMClientContext(
            client_id=client_id,
            client_name="Демо-клиент",
            client_segment=segment,
            tenure_months=18,
            active_products=products,
            open_tickets_count=1,
            open_tickets=[
                CRMOpenTicket(
                    ticket_id="CRM-DEMO-001",
                    subject="Уточнение по обращению",
                    product=products[0],
                    status="in_progress",
                )
            ],
            recent_requests_summary=["Вопрос по активному продукту"],
            latest_appeals=[
                CRMRecentAppeal(
                    request_id="CRM-DEMO-APPEAL-001",
                    timestamp=datetime.fromisoformat("2026-11-30T10:00:00+03:00"),
                    summary="Клиент уточнял условия обслуживания",
                )
            ],
        )

    def get_context(self, client_id: str) -> tuple[CRMClientContext, bool]:
        delay = self.retry_policy.initial_backoff_seconds
        for attempt in range(self.retry_policy.max_attempts):
            try:
                self.circuit_breaker.before_call()
                context = self._fetcher(client_id)
            except CircuitOpenError:
                break
            except (TimeoutError, ConnectionError):
                self.circuit_breaker.record_failure()
                if attempt + 1 >= self.retry_policy.max_attempts:
                    break
                self._sleep(delay)
                delay = min(delay * 2, self.retry_policy.max_backoff_seconds)
            else:
                self.circuit_breaker.record_success()
                return context, False

        return CRMClientContext(client_id=client_id, is_enriched=False), True
