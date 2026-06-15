from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import TYPE_CHECKING

from app.evals.models import EvalCase, EvalReport
from app.evals.scorer import evaluate

if TYPE_CHECKING:
    from app.services.langgraph_agent_service import LangGraphAgentService
    from app.services.llm_service import LlmService

logger = logging.getLogger(__name__)

_CASES_DIR = Path(__file__).resolve().parents[2] / "evals" / "cases"


def load_cases(cases_dir: Path | None = None, tags: list[str] | None = None) -> list[EvalCase]:
    """Load all EvalCase objects from YAML files in the cases directory."""
    try:
        import yaml
    except ImportError:
        logger.warning("PyYAML not installed — eval cases cannot be loaded from YAML")
        return []

    directory = cases_dir or _CASES_DIR
    if not directory.exists():
        logger.warning("Eval cases directory not found: %s", directory)
        return []

    cases: list[EvalCase] = []
    for path in sorted(directory.glob("*.y*ml")):
        try:
            raw = yaml.safe_load(path.read_text(encoding="utf-8"))
            if isinstance(raw, list):
                for item in raw:
                    case = EvalCase(**item)
                    if tags is None or any(t in case.tags for t in tags):
                        cases.append(case)
            elif isinstance(raw, dict):
                case = EvalCase(**raw)
                if tags is None or any(t in case.tags for t in tags):
                    cases.append(case)
        except Exception:
            logger.exception("Failed to load eval cases from %s", path)

    logger.info("Loaded %d eval cases from %s", len(cases), directory)
    return cases


class EvalRunner:
    """Runs a list of EvalCases through the agent and returns an EvalReport."""

    def __init__(
        self,
        agent: "LangGraphAgentService",
        llm_service: "LlmService | None" = None,
        eval_username: str = "eval_runner",
        eval_scopes: list[str] | None = None,
    ) -> None:
        self.agent        = agent
        self.llm_service  = llm_service
        self.eval_username = eval_username
        self.eval_scopes  = eval_scopes or ["chat:basic"]

    async def run(
        self,
        cases: list[EvalCase] | None = None,
        tags: list[str] | None = None,
    ) -> EvalReport:
        """Run all (or filtered) eval cases and return aggregated report."""
        if cases is None:
            cases = load_cases(tags=tags)

        if not cases:
            logger.warning("No eval cases to run")
            return EvalReport.from_results([])

        results = []
        for case in cases:
            logger.info("Running eval case %s: %r", case.id, case.message[:60])
            start = time.perf_counter()
            try:
                response = await self.agent.reply(
                    message=case.message,
                    session_id=f"eval-{case.id}",
                    username=self.eval_username,
                    user_scopes=self.eval_scopes,
                )
                duration_ms = int((time.perf_counter() - start) * 1000)
                result = await evaluate(
                    case=case,
                    actual_route=response.route,
                    actual_source=response.source,
                    actual_reply=response.reply,
                    guardrail_allowed=response.guardrail.allowed,
                    duration_ms=duration_ms,
                    llm_service=self.llm_service,
                )
            except Exception:
                duration_ms = int((time.perf_counter() - start) * 1000)
                logger.exception("Eval case %s raised an exception", case.id)
                from app.evals.models import EvalResult
                result = EvalResult(
                    case_id=case.id,
                    passed=False,
                    score=0.0,
                    actual_route="error",
                    actual_source="error",
                    actual_reply="",
                    duration_ms=duration_ms,
                    guardrail_allowed=True,
                    failures=["unhandled exception during eval"],
                )

            status = "PASS" if result.passed else "FAIL"
            logger.info(
                "Eval case %s → %s (score=%.2f, %dms)",
                case.id, status, result.score, result.duration_ms,
            )
            results.append(result)

        report = EvalReport.from_results(results)
        logger.info(
            "Eval complete: %d/%d passed (accuracy=%.1f%%, p95=%dms)",
            report.passed, report.total,
            report.accuracy * 100,
            report.p95_duration_ms,
        )
        return report
