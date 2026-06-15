from __future__ import annotations

import logging
from typing import Any

import mcp.types as types
from mcp.server import Server
from mcp.server.sse import SseServerTransport

from app.rag.retriever import VectorRetriever
from app.services.backend_client import BackendClient

logger = logging.getLogger(__name__)

_SERVER_NAME    = "opsagent-mcp"
_MESSAGES_PATH  = "/mcp/messages"


def build_mcp_server(
    backend_client: BackendClient,
    vector_retriever: VectorRetriever,
) -> tuple[Server, SseServerTransport]:
    """Construct the real MCP Server and its SSE transport.

    Call once during application startup (lifespan).
    Returns (server, sse_transport) — store both on app.state.

    Route handlers in main.py:
        GET  /mcp/sse      → calls sse_transport.connect_sse(...)
        POST /mcp/messages → calls sse_transport.handle_post_message(...)
    """
    server = Server(_SERVER_NAME)

    @server.list_tools()
    async def list_tools() -> list[types.Tool]:
        return [
            types.Tool(
                name="get_customers",
                description="Fetch banking customers from the OpsAgent Java backend.",
                inputSchema={
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": (
                                "Optional free-text filter. "
                                "Leave empty to return all customers."
                            ),
                        }
                    },
                    "required": [],
                },
            ),
            types.Tool(
                name="search_knowledge_base",
                description=(
                    "Search banking policy and operations knowledge documents "
                    "(KYC, card disputes, account freezes, SOPs)."
                ),
                inputSchema={
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "Banking question or policy search text.",
                        }
                    },
                    "required": ["query"],
                },
            ),
        ]

    @server.call_tool()
    async def call_tool(
        name: str,
        arguments: dict[str, Any] | None,
    ) -> list[types.TextContent]:
        args = arguments or {}
        if name == "get_customers":
            return await _handle_get_customers(backend_client, args)
        if name == "search_knowledge_base":
            return await _handle_search_knowledge(vector_retriever, args)
        raise ValueError(f"Unknown MCP tool: {name!r}")

    sse_transport = SseServerTransport(_MESSAGES_PATH)
    return server, sse_transport


async def _handle_get_customers(
    backend_client: BackendClient,
    args: dict[str, Any],
) -> list[types.TextContent]:
    try:
        customers = await backend_client.fetch_customers()
        if not customers:
            text = "No customers found in the banking backend."
        else:
            lines = [f"Found {len(customers)} customer(s):"]
            for c in customers:
                lines.append(
                    f"  • {c.full_name}  "
                    f"(id={c.id}, email={c.email}, status={c.status})"
                )
            text = "\n".join(lines)
    except Exception as exc:
        logger.exception("MCP tool get_customers failed")
        text = f"Error fetching customers: {exc}"
    return [types.TextContent(type="text", text=text)]


async def _handle_search_knowledge(
    vector_retriever: VectorRetriever,
    args: dict[str, Any],
) -> list[types.TextContent]:
    query = str(args.get("query", "")).strip()
    if not query:
        return [types.TextContent(
            type="text",
            text="Please provide a non-empty query to search the knowledge base.",
        )]
    try:
        matches = await vector_retriever.retrieve(query)
        if not matches:
            text = (
                "No matching banking knowledge documents found. "
                "Try asking about KYC, card disputes, or account freezes."
            )
        else:
            text = "\n\n".join(m.text for m in matches)
    except Exception as exc:
        logger.exception("MCP tool search_knowledge_base failed")
        text = f"Error searching knowledge base: {exc}"
    return [types.TextContent(type="text", text=text)]
