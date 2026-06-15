from abc import ABC, abstractmethod
from typing import Any

from app.models import McpToolCallResponse, McpToolDescriptor


class McpToolAdapter(ABC):
    """Base class for tools exposed via the internal REST MCP API.

    Each subclass declares:
      name         – unique tool identifier
      description  – human-readable description
      input_schema – JSON Schema object (type/properties/required)
    """

    name: str
    description: str
    input_schema: dict[str, Any]   # must be a valid JSON Schema object

    def describe(self) -> McpToolDescriptor:
        return McpToolDescriptor(
            name=self.name,
            description=self.description,
            input_schema=self.input_schema,
        )

    @abstractmethod
    async def invoke(self, arguments: dict[str, Any]) -> McpToolCallResponse:
        pass
