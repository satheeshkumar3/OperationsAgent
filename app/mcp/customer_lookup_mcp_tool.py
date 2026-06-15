import logging
from typing import Any

from app.mcp.tool_adapter import McpToolAdapter
from app.models import McpToolCallResponse
from app.services.backend_client import BackendClient

logger = logging.getLogger(__name__)


class CustomerLookupMcpTool(McpToolAdapter):
    name = "get_customers"
    description = "Fetch banking customers from the OpsAgent Java backend."
    input_schema = {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": (
                    "Optional free-text filter describing which customers to fetch. "
                    "Leave empty to return all customers."
                ),
            }
        },
        "required": [],
    }

    def __init__(self, backend_client: BackendClient) -> None:
        self._backend_client = backend_client

    async def invoke(self, arguments: dict[str, Any]) -> McpToolCallResponse:
        try:
            customers = await self._backend_client.fetch_customers()
            if not customers:
                content = "No customers found in the banking backend."
            else:
                names = ", ".join(c.full_name for c in customers)
                content = f"Found {len(customers)} customer(s): {names}."
        except Exception as exc:
            logger.exception("CustomerLookupMcpTool.invoke failed")
            content = f"Error fetching customers: {exc}"

        return McpToolCallResponse(
            tool_name=self.name,
            content=content,
            source="mcp",
        )
