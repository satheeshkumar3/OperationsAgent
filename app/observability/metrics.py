from __future__ import annotations

import time
from contextlib import contextmanager
from typing import Generator

try:
    from prometheus_client import (
        Counter,
        Histogram,
        REGISTRY,
        generate_latest,
        CONTENT_TYPE_LATEST,
    )
    _PROMETHEUS_AVAILABLE = True
except ImportError:
    _PROMETHEUS_AVAILABLE = False


class _NoopCounter:
    def labels(self, **_kw): return self
    def inc(self, amount: float = 1) -> None: pass


class _NoopHistogram:
    def labels(self, **_kw): return self
    def observe(self, val: float) -> None: pass
    @contextmanager
    def time(self) -> Generator[None, None, None]:
        yield


class AgentMetrics:
    """Thin wrapper so the rest of the app never imports prometheus_client directly."""

    def __init__(self, enabled: bool = True) -> None:
        self.enabled = enabled and _PROMETHEUS_AVAILABLE

        if self.enabled:
            self.requests_total = Counter(
                "opsagent_requests_total",
                "Total agent requests by route",
                ["route"],
            )
            self.request_duration = Histogram(
                "opsagent_request_duration_seconds",
                "Agent request latency in seconds",
                ["route"],
                buckets=[0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0],
            )
            self.errors_total = Counter(
                "opsagent_errors_total",
                "Agent errors by route and error type",
                ["route", "error_type"],
            )
            self.guardrail_blocks = Counter(
                "opsagent_guardrail_blocks_total",
                "Requests blocked by guardrails",
                ["category"],
            )
            self.approval_submissions = Counter(
                "opsagent_approval_submissions_total",
                "Approval requests submitted",
            )
            self.llm_tokens = Counter(
                "opsagent_llm_tokens_total",
                "LLM tokens consumed",
                ["provider"],
            )
            self.circuit_breaker_opens = Counter(
                "opsagent_circuit_breaker_opens_total",
                "Number of times the backend circuit breaker opened",
            )
            self.llm_cost_usd = Counter(
                "opsagent_llm_cost_usd_total",
                "Estimated LLM cost in USD",
                ["provider", "route"],
            )
            self.feedback_total = Counter(
                "opsagent_feedback_total",
                "User feedback ratings submitted",
                ["rating", "route"],
            )
        else:
            self.requests_total        = _NoopCounter()     # type: ignore[assignment]
            self.request_duration      = _NoopHistogram()   # type: ignore[assignment]
            self.errors_total          = _NoopCounter()     # type: ignore[assignment]
            self.guardrail_blocks      = _NoopCounter()     # type: ignore[assignment]
            self.approval_submissions  = _NoopCounter()     # type: ignore[assignment]
            self.llm_tokens            = _NoopCounter()     # type: ignore[assignment]
            self.circuit_breaker_opens = _NoopCounter()     # type: ignore[assignment]
            self.llm_cost_usd          = _NoopCounter()     # type: ignore[assignment]
            self.feedback_total        = _NoopCounter()     # type: ignore[assignment]

    def record_request(self, route: str, duration_s: float) -> None:
        self.requests_total.labels(route=route).inc()
        self.request_duration.labels(route=route).observe(duration_s)

    def record_error(self, route: str, error_type: str) -> None:
        """Record a per-route error.

        error_type examples:
          tool_error       — backend/tool call failed
          retrieval_error  — vector search or LLM synthesis failed
          llm_error        — LLM call failed during routing or synthesis
          action_error     — approval submission failed
          guardrail_error  — guardrail evaluation itself failed
          circuit_open     — circuit breaker rejected the call
        """
        self.errors_total.labels(route=route, error_type=error_type).inc()

    def record_guardrail_block(self, category: str) -> None:
        self.guardrail_blocks.labels(category=category).inc()

    def record_approval_submission(self) -> None:
        self.approval_submissions.inc()

    def record_llm_tokens(self, provider: str, tokens: int) -> None:
        self.llm_tokens.labels(provider=provider).inc(tokens)

    def record_circuit_open(self) -> None:
        self.circuit_breaker_opens.inc()

    def record_llm_cost(self, provider: str, route: str, cost_usd: float) -> None:
        if cost_usd > 0:
            self.llm_cost_usd.labels(provider=provider, route=route).inc(cost_usd)

    def record_feedback(self, rating: int, route: str) -> None:
        label = "up" if rating > 0 else "down"
        self.feedback_total.labels(rating=label, route=route).inc()

    def prometheus_output(self) -> tuple[bytes, str]:
        """Return (body_bytes, content_type) for the /metrics endpoint."""
        if self.enabled:
            return generate_latest(REGISTRY), CONTENT_TYPE_LATEST
        return b"# prometheus_client not installed\n", "text/plain; charset=utf-8"
