from app.security.scopes import TOOL_CUSTOMER_LOOKUP
from app.services.backend_client import BackendClient
from app.tools.base import AgentTool


class CustomerLookupTool(AgentTool):
    name = "get_customers"
    description = "Fetch banking customers from the Java backend."
    required_scopes = [TOOL_CUSTOMER_LOOKUP]

    def __init__(self, backend_client: BackendClient) -> None:
        self.backend_client = backend_client

    async def run(self, message: str) -> str:
        customers = await self.backend_client.fetch_customers()
        if not customers:
            return "There are no customers in the system yet."

        lines = [f"Found **{len(customers)} customer(s)**:\n"]
        for c in customers:
            lines.append(f"• **{c.full_name}** — {c.email} (Status: {c.status})")
        return "\n".join(lines)
