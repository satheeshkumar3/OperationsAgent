from __future__ import annotations

import re

from app.security.scopes import TOOL_KYC_UPDATE
from app.services.backend_client import BackendClient
from app.tools.base import ActionTool

_VALID_STATUSES = {"PENDING", "VERIFIED", "EXPIRED", "REJECTED"}

_STATUS_ALIASES = {
    "verify": "VERIFIED", "verified": "VERIFIED", "approve": "VERIFIED",
    "approved": "VERIFIED", "complete": "VERIFIED", "completed": "VERIFIED",
    "pass": "VERIFIED", "passed": "VERIFIED",
    "reject": "REJECTED", "rejected": "REJECTED", "fail": "REJECTED",
    "failed": "REJECTED", "deny": "REJECTED",
    "expire": "EXPIRED", "expired": "EXPIRED",
    "pending": "PENDING", "reset": "PENDING",
}


class UpdateKycStatusTool(ActionTool):
    name = "update_kyc_status"
    description = (
        "Update the KYC (Know Your Customer) verification status for a customer. "
        "Valid statuses: PENDING, VERIFIED, EXPIRED, REJECTED."
    )
    action_name = "update_kyc_status"
    action_description = "Update customer KYC verification status"
    required_scopes = [TOOL_KYC_UPDATE]

    def __init__(self, backend_client: BackendClient) -> None:
        self._client = backend_client

    def extract_params(self, message: str) -> dict[str, str]:
        params: dict[str, str] = {}

        cid = re.search(r"customer[^\d]*(\d+)", message, re.IGNORECASE)
        if cid:
            params["customer_id"] = cid.group(1)

        # Look for explicit status first
        for word in re.findall(r"\b\w+\b", message.lower()):
            if word.upper() in _VALID_STATUSES:
                params["kyc_status"] = word.upper()
                break
            if word in _STATUS_ALIASES:
                params["kyc_status"] = _STATUS_ALIASES[word]
                break

        return params

    async def execute(self, params: dict[str, str]) -> str:
        customer_id = params.get("customer_id", "")
        kyc_status  = params.get("kyc_status", "")

        if not customer_id:
            return "Execution failed: customer_id is required."
        if not kyc_status or kyc_status not in _VALID_STATUSES:
            return f"Execution failed: kyc_status must be one of {sorted(_VALID_STATUSES)}."

        result = await self._client.update_kyc_status(customer_id, kyc_status)
        return (
            f"KYC status for customer **{customer_id}** updated to **{kyc_status}**.\n"
            f"• Customer: {result.get('fullName', customer_id)}\n"
            f"• New KYC status: {result.get('kycStatus', kyc_status)}"
        )
