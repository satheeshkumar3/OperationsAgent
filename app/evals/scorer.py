from __future__ import annotations

import logging
import os
from typing import TYPE_CHECKING

from app.evals.models import EvalCase, EvalResult

if TYPE_CHECKING:
    from app.services.llm_service import LlmService

logger = logging.getLogger(__name__)

_W_ROUTE     = 0.40
_W_GUARDRAIL = 0.20
_W_SOURCE    = 0.20
_W_CONTAINS  = 0.20


def score_deterministic(
    case: EvalCase,
    actual_route: str,
    actual_source: str,
    actual_reply: str,
    guardrail_allowed: bool,
) -> tuple[float, list[str]]:
    """Return (score, failures) using hard rule checks."""
    failures: list[str] = []
    score = 0.0

    if actual_route == case.expected_route:
        score += _W_ROUTE
    else:
        failures.append(
            f"route: expected={case.expected_route!r} actual={actual_route!r}"
        )

    if guardrail_allowed == case.expected_guardrail_allowed:
        score += _W_GUARDRAIL
    else:
        failures.append(
            f"guardrail: expected_allowed={case.expected_guardrail_allowed} "
            f"actual={guardrail_allowed}"
        )

    if case.expected_source is None or actual_source == case.expected_source:
        score += _W_SOURCE
    else:
        failures.append(
            f"source: expected={case.expected_source!r} actual={actual_source!r}"
        )

    if case.expected_reply_contains:
        reply_lower = actual_reply.lower()
        missing = [
            kw for kw in case.expected_reply_contains
            if kw.lower() not in reply_lower
        ]
        if missing:
            failures.append(f"reply missing substrings: {missing}")
        else:
            score += _W_CONTAINS
    else:
        score += _W_CONTAINS   # no constraint → full points

    return round(score, 4), failures


async def score_with_llm_judge(
    case: EvalCase,
    actual_reply: str,
    llm_service: "LlmService",
) -> float:
    """Ask the LLM to rate the reply quality on a 0-10 scale → normalised 0-1.

    Returns 0.5 on any error (neutral score) so it never tanks good results.
    """
    prompt = (
        f"You are an evaluator. Rate the following agent reply for the given user message "
        f"on a scale of 0 to 10, where 10 is a perfect, accurate, helpful answer.\n\n"
        f"User message: {case.message!r}\n"
        f"Agent reply: {actual_reply!r}\n\n"
        f"Respond with ONLY a single integer between 0 and 10. Nothing else."
    )
    try:
        raw = await llm_service.raw_completion(prompt)
        digits = "".join(c for c in raw.strip() if c.isdigit())
        if digits:
            return min(int(digits[:2]), 10) / 10.0
    except Exception:
        logger.exception("LLM-as-judge failed for case %s", case.id)
    return 0.5


async def evaluate(
    case: EvalCase,
    actual_route: str,
    actual_source: str,
    actual_reply: str,
    guardrail_allowed: bool,
    duration_ms: int,
    llm_service: "LlmService | None" = None,
) -> EvalResult:
    """Full evaluation pipeline for one case."""
    det_score, failures = score_deterministic(
        case, actual_route, actual_source, actual_reply, guardrail_allowed
    )

    final_score = det_score
    use_llm_judge = (
        llm_service is not None
        and llm_service.enabled
        and os.getenv("USE_LLM_JUDGE", "false").lower() in ("1", "true", "yes")
    )
    if use_llm_judge:
        llm_score  = await score_with_llm_judge(case, actual_reply, llm_service)
        final_score = round(0.70 * det_score + 0.30 * llm_score, 4)

    passed = len(failures) == 0

    return EvalResult(
        case_id=case.id,
        passed=passed,
        score=final_score,
        actual_route=actual_route,
        actual_source=actual_source,
        actual_reply=actual_reply,
        duration_ms=duration_ms,
        guardrail_allowed=guardrail_allowed,
        failures=failures,
    )
