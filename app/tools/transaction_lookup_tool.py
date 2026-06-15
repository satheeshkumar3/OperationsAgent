from __future__ import annotations

import re

from app.security.scopes import TOOL_CUSTOMER_LOOKUP
from app.services.backend_client import BackendClient
from app.tools.base import AgentTool

_ACCOUNT_ID_RE = re.compile(r"\b(?:account[_\s]?id\s*[:#=]?\s*|account\s+)(\d+)\b", re.I)


class TransactionLookupTool(AgentTool):
    name = "get_transactions"
    description = "Fetch transactions from the Java backend, optionally filtered by account ID."
    required_scopes = [TOOL_CUSTOMER_LOOKUP]

    def __init__(self, backend_client: BackendClient) -> None:
        self._client = backend_client

    async def run(self, message: str) -> str:
        # Try to extract an account ID from the message for filtered lookup
        account_id: str | None = None
        match = _ACCOUNT_ID_RE.search(message)
        if match:
            account_id = match.group(1)

        transactions = await self._client.fetch_transactions(account_id=account_id)

        if not transactions:
            suffix = f" for account {account_id}" if account_id else ""
            return f"No transactions found{suffix}."

        lines = [f"Found **{len(transactions)} transaction(s)**:\n"]
        for t in transactions:
            txn_id   = t.get("id", "?")
            amount   = t.get("amount", "N/A")
            txn_type = t.get("transactionType", "Unknown")
            timestamp = t.get("timestamp", "Unknown date")
            ref      = t.get("referenceNumber", "")
            desc     = t.get("description", "")
            ref_str  = f" [{ref}]" if ref else ""
            desc_str = f" — {desc}" if desc else ""
            lines.append(
                f"• Txn **{txn_id}**{ref_str} | {txn_type} | Amount: {amount} | {timestamp}{desc_str}"
            )
        return "\n".join(lines)
