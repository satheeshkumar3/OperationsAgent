import logging
from typing import Any

from app.mcp.tool_adapter import McpToolAdapter
from app.models import McpToolCallResponse
from app.rag.retriever import VectorRetriever

logger = logging.getLogger(__name__)


class KnowledgeSearchMcpTool(McpToolAdapter):
    name = "search_knowledge_base"
    description = (
        "Search banking policy and operations knowledge documents "
        "(KYC, card disputes, account freezes, SOPs)."
    )
    input_schema = {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "Banking question or policy search text.",
            }
        },
        "required": ["query"],
    }

    def __init__(self, vector_retriever: VectorRetriever) -> None:
        self._vector_retriever = vector_retriever

    async def invoke(self, arguments: dict[str, Any]) -> McpToolCallResponse:
        query = str(arguments.get("query", "")).strip()
        if not query:
            return McpToolCallResponse(
                tool_name=self.name,
                content="Please provide a non-empty query to search the knowledge base.",
                source="mcp",
            )

        try:
            matches = await self._vector_retriever.retrieve(query)
            if not matches:
                content = (
                    "No matching banking knowledge documents found. "
                    "Try asking about KYC, card disputes, or account freezes."
                )
            else:
                content = "\n\n---\n\n".join(
                    f"[{m.source}]\n{m.text}" for m in matches
                )
        except Exception as exc:
            logger.exception("KnowledgeSearchMcpTool.invoke failed")
            content = f"Error searching knowledge base: {exc}"

        return McpToolCallResponse(
            tool_name=self.name,
            content=content,
            source="mcp",
        )
