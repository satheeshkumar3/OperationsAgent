from __future__ import annotations

import re

from app.security.scopes import TOOL_DISPUTE_CREATE
from app.services.backend_client import BackendClient
from app.tools.base import ActionTool


class CreateDisputeTool(ActionTool):
    name = "create_dispute"
    description = (
        "Create a new dispute / chargeback request for a customer transaction. "
        "Requires customer ID, amount, and a description of the issue."
    )
    action_name = "create_dispute"
    action_description = "Create dispute record for customer"
    required_scopes = [TOOL_DISPUTE_CREATE]

    def __init__(self, backend_client: BackendClient) -> None:
        self._client = backend_client

    def extract_params(self, message: str) -> dict[str, str]:
        params: dict[str, str] = {}

        # customer / account ID
        cid = re.search(r"customer[^\d]*(\d+)", message, re.IGNORECASE)
        if cid:
            params["customer_id"] = cid.group(1)

        aid = re.search(r"account[^\d]*(\d+)", message, re.IGNORECASE)
        if aid:
            params["account_id"] = aid.group(1)

        # amount — "$123.45" or "123.45"
        amt = re.search(r"\$?\s*(\d+(?:\.\d{1,4})?)", message)
        if amt:
            params["amount"] = amt.group(1)

        # description — everything after "dispute" or "chargeback" keyword, trimmed
        desc_match = re.search(
            r"(?:dispute|chargeback|initiate dispute for?|raise dispute)[:\s]+(.+)",
            message, re.IGNORECASE
        )
        if desc_match:
            params["description"] = desc_match.group(1).strip()[:500]
        else:
            params["description"] = message[:500]

        return params

    async def execute(self, params: dict[str, str]) -> str:
        customer_id = params.get("customer_id", "")
        if not customer_id:
            return "Execution failed: customer_id is required to create a dispute."

        amount = params.get("amount", "")
        if not amount:
            return "Execution failed: amount is required to create a dispute."

        description = params.get("description", "Dispute submitted via OpsAgent AI.")
        account_id  = params.get("account_id")

        result = await self._client.create_dispute(
            customer_id=customer_id,
            account_id=account_id,
            amount=amount,
            description=description,
        )
        dispute_id = result.get("id", "?")
        status     = result.get("status", "OPEN")
        return (
            f"Dispute **#{dispute_id}** created successfully.\n"
            f"• Customer: {customer_id}\n"
            f"• Amount: ${amount}\n"
            f"• Status: {status}\n"
            f"• Description: {description}"
        )
