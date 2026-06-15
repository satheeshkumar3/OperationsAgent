from app.tools.base import AgentTool


class ToolRegistry:
    def __init__(self, tools: list[AgentTool]) -> None:
        self._tools = {tool.name: tool for tool in tools}

    def get(self, tool_name: str) -> AgentTool | None:
        return self._tools.get(tool_name)

    def list_names(self) -> list[str]:
        return list(self._tools.keys())
