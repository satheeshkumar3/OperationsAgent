from typing import Any

from app.models import McpToolCallResponse, McpToolDescriptor


class LocalMcpServer:
    """In-process tool registry used by the internal REST MCP API
    (GET /api/v1/mcp/tools, POST /api/v1/mcp/call).

    This is separate from the real MCP SSE server (opsagent_mcp_server.py)
    which speaks the full Model Context Protocol over SSE.
    """

    def __init__(self, tools: list["McpToolAdapter"]) -> None:  # type: ignore[name-defined]
        self._tools = {tool.name: tool for tool in tools}

    def list_tools(self) -> list[McpToolDescriptor]:
        return [tool.describe() for tool in self._tools.values()]

    async def call_tool(
        self, tool_name: str, arguments: dict[str, Any]
    ) -> McpToolCallResponse:
        tool = self._tools.get(tool_name)
        if tool is None:
            available = ", ".join(sorted(self._tools.keys()))
            return McpToolCallResponse(
                tool_name=tool_name,
                content=f"Unknown tool '{tool_name}'. Available: {available}.",
                source="mcp",
            )
        return await tool.invoke(arguments)
