from __future__ import annotations

from app.security.scopes import TOOL_CUSTOMER_SEARCH
from app.services.backend_client import BackendClient
from app.tools.base import AgentTool


class CustomerSearchTool(AgentTool):
    name = "search_customers"
    description = "Search customers by name or email address."
    required_scopes = [TOOL_CUSTOMER_SEARCH]

    def __init__(self, backend_client: BackendClient) -> None:
        self.backend_client = backend_client

    async def run(self, message: str) -> str:
        query = self._extract_query(message)
        if not query:
            return "Please provide a name or email to search for. Example: 'search for John Smith'"

        customers = await self.backend_client.search_customers(query)
        if not customers:
            return f"No customers found matching **{query}**."

        lines = [f"Found **{len(customers)} customer(s)** matching '{query}':\n"]
        for c in customers:
            lines.append(
                f"• **{c.full_name}** (ID: {c.id}) — {c.email} | "
                f"Status: {c.status} | KYC: {c.kyc_status}"
            )
        return "\n".join(lines)

    def _extract_query(self, message: str) -> str:
        import re
        # Strip common prefixes: "search for", "find", "look up", "lookup"
        cleaned = re.sub(
            r"(?i)^(search\s+(for|customer)?|find\s+(customer)?|look\s*up\s*(customer)?)\s*",
            "", message.strip()
        ).strip()
        # Drop trailing punctuation
        return re.sub(r"[?.!]+$", "", cleaned).strip()
