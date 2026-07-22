from __future__ import annotations

import logging

from fastapi import APIRouter, Depends, Query, Request

from app.evals.models import EvalCase, EvalReport
from app.evals.runner import EvalRunner, load_cases
from app.models import UserRecord
from app.security.dependencies import require_scopes
from app.security.scopes import (
    ADMIN, CHAT_BASIC,
    TOOL_KNOWLEDGE_SEARCH, TOOL_CUSTOMER_LOOKUP,
    TOOL_ACCOUNT_FREEZE, TOOL_ACCOUNT_UNFREEZE, TOOL_FLAG_REVIEW,
)

router = APIRouter(prefix="/api/v1/evals", tags=["evals"])
logger = logging.getLogger(__name__)


@router.get("/cases", response_model=list[EvalCase])
async def list_eval_cases(
    tag: list[str] | None = Query(default=None),
    _user: UserRecord = Depends(require_scopes(ADMIN)),
) -> list[EvalCase]:
    """Return all eval cases, optionally filtered by tags."""
    return load_cases(tags=tag or None)


@router.post("/run", response_model=EvalReport)
async def run_evals(
    request: Request,
    tag: list[str] | None = Query(default=None),
    _user: UserRecord = Depends(require_scopes(ADMIN)),
) -> EvalReport:
    """Run the evaluation suite and return the EvalReport.

    This invokes the live agent for every eval case, so it may take a while.
    Protect in production behind the admin scope.
    """
    agent      = request.app.state.agent
    llm_service = getattr(request.app.state, "llm_service", None)

    runner = EvalRunner(
        agent=agent,
        llm_service=llm_service,
        eval_username="anonymous",
        eval_scopes=[
            CHAT_BASIC, TOOL_KNOWLEDGE_SEARCH, TOOL_CUSTOMER_LOOKUP,
            TOOL_ACCOUNT_FREEZE, TOOL_ACCOUNT_UNFREEZE, TOOL_FLAG_REVIEW,
        ],
    )
    tags = tag or None
    logger.info("Eval run triggered by %s (tags=%s)", _user.username, tags)
    return await runner.run(tags=tags)
