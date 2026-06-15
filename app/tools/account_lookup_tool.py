from __future__ import annotations

import re

from app.security.scopes import TOOL_CUSTOMER_LOOKUP
from app.services.backend_client import BackendClient
from app.tools.base import AgentTool

_CUSTOMER_ID_RE = re.compile(r"\b(?:customer[_\s]?id\s*[:#=]?\s*|customer\s+)(\d+)\b", re.I)


class AccountLookupTool(AgentTool):
    name = "get_accounts"
    description = "Fetch bank accounts from the Java backend, optionally filtered by customer ID."
    required_scopes = [TOOL_CUSTOMER_LOOKUP]

    def __init__(self, backend_client: BackendClient) -> None:
        self._client = backend_client

    async def run(self, message: str) -> str:
        # Try to extract a customer ID from the message for filtered lookup
        customer_id: str | None = None
        match = _CUSTOMER_ID_RE.search(message)
        if match:
            customer_id = match.group(1)

        accounts = await self._client.fetch_accounts(customer_id=customer_id)

        if not accounts:
            suffix = f" for customer {customer_id}" if customer_id else ""
            return f"No accounts found{suffix}."

        lines = [f"Found **{len(accounts)} account(s)**:\n"]
        for a in accounts:
            acc_id      = a.get("id", "?")
            acc_number  = a.get("accountNumber", "")
            acc_type    = a.get("accountType", "Unknown")
            balance     = a.get("balance", "N/A")
            status      = a.get("status", "Unknown")
            customer_id = a.get("customerId", "")
            cust_str    = f" | Customer: {customer_id}" if customer_id else ""
            lines.append(
                f"• Account **{acc_id}** ({acc_number}) [{acc_type}]{cust_str} | "
                f"Balance: {balance} | Status: {status}"
            )
        return "\n".join(lines)
