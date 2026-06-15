from __future__ import annotations

from app.security.scopes import TOOL_FLAG_REVIEW
from app.services.backend_client import BackendClient
from app.tools.base import ActionTool
from app.tools.patterns import ACCOUNT_ID_PATTERN


class FlagForReviewTool(ActionTool):
    name = "flag_account_for_review"
    description = "Flag a customer account for manual review — sets status to REVIEW."
    action_name = "flag_account_for_review"
    action_description = "Flag customer account for manual review (set status → REVIEW)"
    required_scopes = [TOOL_FLAG_REVIEW]

    def __init__(self, backend_client: BackendClient) -> None:
        self._client = backend_client

    def extract_params(self, message: str) -> dict[str, str]:
        match = ACCOUNT_ID_PATTERN.search(message)
        return {"account_id": match.group(1)} if match else {}

    async def execute(self, params: dict[str, str]) -> str:
        account_id = params.get("account_id", "")
        if not account_id:
            return "Execution failed: no account_id in approved params."
        result = await self._client.update_account_status(account_id, "REVIEW")
        return (
            f"Account {account_id} has been flagged for manual review. "
            f"Backend response: {result.get('status', 'ok')}"
        )
