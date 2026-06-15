import logging

from app.models import ToolCallResponse
from app.security.scopes import user_has_all_scopes
from app.services.tool_registry import ToolRegistry
from app.services.tool_selector import ToolSelector

logger = logging.getLogger(__name__)


class ToolCallingService:
    def __init__(self, tool_selector: ToolSelector, tool_registry: ToolRegistry) -> None:
        self.tool_selector = tool_selector
        self.tool_registry = tool_registry

    async def reply(
        self,
        message: str,
        caller_scopes: list[str],
    ) -> ToolCallResponse:
        """Select and run the appropriate tool, enforcing per-tool scopes."""
        tool_name = self.tool_selector.select(message)
        if tool_name is None:
            logger.debug("No tool matched message; available: %s", ", ".join(self.tool_registry.list_names()))
            return ToolCallResponse(
                reply="I wasn't sure what data you're looking for. Try asking about customers, accounts, or balances.",
                source="agent",
                tool_name=None,
            )

        tool = self.tool_registry.get(tool_name)
        if tool is None:
            return ToolCallResponse(
                reply="That data lookup isn't available right now. Please try again later.",
                source="agent",
                tool_name=tool_name,
            )

        if not user_has_all_scopes(caller_scopes, getattr(tool, "required_scopes", []) or []):
            return ToolCallResponse(
                reply="You don't have permission to access that data. Please contact your administrator.",
                source="permission-denied",
                tool_name=tool_name,
            )

        result = await tool.run(message)
        return ToolCallResponse(reply=result, source="tool", tool_name=tool_name)
