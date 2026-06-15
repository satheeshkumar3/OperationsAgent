from __future__ import annotations

import json
import logging
import re
from typing import TYPE_CHECKING

from app.models import ConversationTurn, RetrievalChatResponse
from app.rag.context import build_context
from app.rag.retriever import VectorRetriever
from app.services.llm_service import RAG_SYNTHESIS_PROMPT

if TYPE_CHECKING:
    from app.rag.vector_store.base import VectorStore
    from app.services.llm_service import LlmService

logger = logging.getLogger(__name__)

# Only run relevance pre-filter when there are ≤ this many documents.
# For large document sets, vector search is faster and more reliable.
_MAX_DOCS_FOR_PREFILTER = 10


class RetrievalChatService:
    def __init__(
        self,
        vector_retriever: VectorRetriever,
        llm_service: "LlmService | None" = None,
        vector_store: "VectorStore | None" = None,
    ) -> None:
        self._vector_retriever = vector_retriever
        self._llm_service = llm_service
        self._vector_store = vector_store

    async def reply(
        self,
        message: str,
        user_scopes: list[str] | None = None,
    ) -> RetrievalChatResponse:
        # ── Step 1: Relevance pre-filter via document summaries (optional) ────
        # When the document set is small, ask the LLM to identify which documents
        # are likely relevant before doing expensive vector search.
        source_filter: list[str] | None = None
        if self._vector_store and self._llm_service and self._llm_service.enabled:
            source_filter = await self._select_relevant_documents(message)
            if source_filter is not None and len(source_filter) == 0:
                return RetrievalChatResponse(
                    reply=(
                        "I looked through the uploaded documents but none of them seem to cover your question. "
                        "Try rephrasing it, or upload a relevant document from the Knowledge page."
                    ),
                    source="knowledge-base",
                    documents=[],
                )

        # ── Step 2: Vector + hybrid retrieval (ACL-filtered) ─────────────────
        matches = await self._vector_retriever.retrieve(message, user_scopes=user_scopes)

        # Filter to pre-selected sources if applicable
        if source_filter is not None:
            matches = [m for m in matches if m.source in source_filter]

        if not matches:
            return RetrievalChatResponse(
                reply=(
                    "I couldn't find anything relevant in the knowledge base for your question. "
                    "Try rephrasing it, or upload a relevant document from the Knowledge page."
                ),
                source="knowledge-base",
                documents=[],
            )

        # ── Step 3: Fetch summaries for context augmentation ─────────────────
        summaries: dict[str, str] = {}
        if self._vector_store:
            unique_sources = list(dict.fromkeys(m.source for m in matches))
            for source in unique_sources:
                try:
                    doc_summary = await self._vector_store.get_document_summary(source)
                    if doc_summary and doc_summary.full_summary:
                        summaries[source] = doc_summary.full_summary
                except Exception:
                    pass  # summaries are optional — never block on this

        # ── Step 4: Build summary-augmented context ───────────────────────────
        context, documents = build_context(matches, summaries=summaries or None)

        # ── Step 5: LLM synthesis ─────────────────────────────────────────────
        if self._llm_service and self._llm_service.enabled:
            try:
                reply, _ = await self._llm_service.provider.generate(
                    system_prompt=RAG_SYNTHESIS_PROMPT,
                    messages=[
                        ConversationTurn(
                            role="user",
                            message=f"Question: {message}\n\nRetrieved documents:\n{context}",
                        )
                    ],
                    temperature=0.1,
                    max_tokens=self._llm_service.max_tokens,
                )
                if reply:
                    return RetrievalChatResponse(
                        reply=reply,
                        source="knowledge-base+llm",
                        documents=documents,
                    )
            except Exception as exc:
                logger.warning("LLM synthesis failed, falling back to raw chunks: %s", exc)

        return RetrievalChatResponse(
            reply=context,
            source="knowledge-base",
            documents=documents,
        )

    async def _select_relevant_documents(self, query: str) -> list[str] | None:
        """Return filenames of documents likely relevant to *query*, or None (= search all).

        Fetches all document summaries and asks the LLM to select relevant ones.
        Returns None when:
        - No summaries exist yet
        - Too many documents (> _MAX_DOCS_FOR_PREFILTER)
        - LLM call fails

        Returns [] (empty list) only when LLM explicitly says no documents are relevant.
        """
        if self._vector_store is None:
            return None

        try:
            all_metadata = await self._vector_store.list_document_metadata()
        except Exception:
            return None

        if not all_metadata or len(all_metadata) > _MAX_DOCS_FOR_PREFILTER:
            return None

        # Collect summaries for all documents
        doc_descriptions: dict[str, str] = {}
        for meta in all_metadata:
            try:
                summary = await self._vector_store.get_document_summary(meta.source)
                if summary and summary.full_summary:
                    label = f"{meta.title or meta.source} [{meta.category}]" if meta.category else (meta.title or meta.source)
                    doc_descriptions[meta.source] = f"{label}: {summary.full_summary[:200]}"
                elif meta.title or meta.category:
                    doc_descriptions[meta.source] = f"{meta.title or meta.source} [{meta.category}]"
            except Exception:
                pass

        if not doc_descriptions:
            return None

        docs_list = "\n".join(
            f"- {source}: {desc}" for source, desc in doc_descriptions.items()
        )
        prompt = (
            "Given the following available documents, list ONLY the filenames "
            "that are likely to contain the answer. "
            "If none are relevant, return an empty array. "
            "Respond ONLY with a JSON array of filename strings. No explanation.\n\n"
            f"Available documents:\n{docs_list}"
        )
        try:
            reply, _ = await self._llm_service.provider.generate(  # type: ignore[union-attr]
                system_prompt="You are a document relevance classifier.",
                messages=[ConversationTurn(role="user", message=f"Question: {query}\n\n{prompt}")],
                temperature=0.0,
                max_tokens=100,
            )
            clean = re.sub(r"```[a-z]*\n?|```", "", reply.strip())
            selected: list[str] = json.loads(clean)
            # Validate: only return filenames that actually exist
            valid = {meta.source for meta in all_metadata}
            return [s for s in selected if s in valid]
        except Exception as exc:
            logger.debug("Document pre-filter failed (%s) — searching all documents", exc)
            return None
