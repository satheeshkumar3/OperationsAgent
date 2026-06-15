from __future__ import annotations

from app.security.scopes import TOOL_ACCOUNT_FREEZE
from app.services.backend_client import BackendClient
from app.tools.base import ActionTool
from app.tools.patterns import ACCOUNT_ID_PATTERN


class FreezeAccountTool(ActionTool):
    name = "freeze_account"
    description = "Freeze a customer account — sets its status to FROZEN."
    action_name = "freeze_account"
    action_description = "Freeze customer account (set status → FROZEN)"
    required_scopes = [TOOL_ACCOUNT_FREEZE]

    def __init__(self, backend_client: BackendClient) -> None:
        self._client = backend_client

    def extract_params(self, message: str) -> dict[str, str]:
        match = ACCOUNT_ID_PATTERN.search(message)
        return {"account_id": match.group(1)} if match else {}

    async def execute(self, params: dict[str, str]) -> str:
        account_id = params.get("account_id", "")
        if not account_id:
            return "Execution failed: no account_id in approved params."
        result = await self._client.update_account_status(account_id, "FROZEN")
        return (
            f"Account {account_id} has been frozen. "
            f"Backend response: {result.get('status', 'ok')}"
        )
