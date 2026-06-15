from app.rag.retriever import VectorRetriever
from app.security.scopes import TOOL_KNOWLEDGE_SEARCH
from app.tools.base import AgentTool


class KnowledgeSearchTool(AgentTool):
    name = "search_knowledge_base"
    description = "Search banking policy and operations knowledge documents."
    required_scopes = [TOOL_KNOWLEDGE_SEARCH]

    def __init__(self, vector_retriever: VectorRetriever) -> None:
        self._vector_retriever = vector_retriever

    async def run(self, message: str) -> str:
        matches = await self._vector_retriever.retrieve(message)

        if not matches:
            return (
                "I could not find a matching banking knowledge document. "
                "Try asking about KYC, card disputes, or account freezes."
            )

        return "\n\n---\n\n".join(
            f"[{match.source}]\n{match.text}" for match in matches
        )
