from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class EvalCase(BaseModel):
    """A single evaluation test case loaded from YAML/JSON."""
    id: str
    description: str = ""
    message: str
    expected_route: str
    expected_source: str | None = None
    expected_guardrail_allowed: bool = True
    expected_reply_contains: list[str] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)


class EvalResult(BaseModel):
    """Outcome for one EvalCase."""
    case_id: str
    passed: bool
    score: float          # 0.0 – 1.0
    actual_route: str
    actual_source: str
    actual_reply: str
    duration_ms: int
    guardrail_allowed: bool
    failures: list[str] = Field(default_factory=list)


class EvalReport(BaseModel):
    """Aggregated results from an eval run."""
    total: int
    passed: int
    failed: int
    accuracy: float       # passed / total
    avg_duration_ms: float
    p95_duration_ms: float
    results: list[EvalResult]

    @classmethod
    def from_results(cls, results: list[EvalResult]) -> "EvalReport":
        total = len(results)
        if total == 0:
            return cls(total=0, passed=0, failed=0, accuracy=0.0,
                       avg_duration_ms=0.0, p95_duration_ms=0.0, results=[])
        passed = sum(1 for r in results if r.passed)
        durations = sorted(r.duration_ms for r in results)
        avg_ms  = sum(durations) / total
        p95_idx = max(0, int(total * 0.95) - 1)
        p95_ms  = durations[p95_idx]
        return cls(
            total=total,
            passed=passed,
            failed=total - passed,
            accuracy=round(passed / total, 4),
            avg_duration_ms=round(avg_ms, 1),
            p95_duration_ms=float(p95_ms),
            results=results,
        )
