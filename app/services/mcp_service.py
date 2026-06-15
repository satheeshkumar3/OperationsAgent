from app.mcp.local_mcp_server import LocalMcpServer
from app.models import McpToolCallRequest, McpToolCallResponse, McpToolDescriptor


class McpService:
    def __init__(self, mcp_server: LocalMcpServer) -> None:
        self.mcp_server = mcp_server

    def list_tools(self) -> list[McpToolDescriptor]:
        return self.mcp_server.list_tools()

    async def call_tool(self, request: McpToolCallRequest) -> McpToolCallResponse:
        return await self.mcp_server.call_tool(request.tool_name, request.arguments)
