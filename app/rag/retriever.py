from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

from app.rag.embedding.base import EmbeddingProvider
from app.rag.reranker.base import RankedChunk
from app.rag.vector_store.base import VectorStore

if TYPE_CHECKING:
    from app.rag.reranker.base import Reranker
    from app.services.llm_service import LlmService

logger = logging.getLogger(__name__)


@dataclass
class KnowledgeChunk:
    """A retrieved knowledge document fragment with its source filename."""
    source: str
    text:   str


def _preprocess_query(query: str) -> str:
    """Normalise whitespace. Case and punctuation are preserved for BM25 and embeddings."""
    return re.sub(r"\s+", " ", query.strip())


class VectorRetriever:
    """Query-time retrieval pipeline.

    Steps:
      1. Preprocess query
      2. HyDE expansion — LLM writes hypothetical answer, averaged with query embedding
      3. Hybrid search (vector cosine + BM25 RRF) — returns `candidates` results
      4. Reranking — BGE cross-encoder or LLM scorer, returns top `limit` chunks

    Fallback chain:
      Embedding fails    → BM25-only search
      Hybrid fails       → BM25-only search
      Reranker fails     → RRF order from step 3

    ACL + expiry filtering applied inside the SQL (pg_vector.py).
    """

    def __init__(
        self,
        embedding_provider: EmbeddingProvider,
        vector_store:       VectorStore,
        score_threshold:    float = 0.35,
        llm_service:        "LlmService | None"  = None,
        reranker:           "Reranker | None"     = None,
        # How many candidates to fetch before reranking (more = better reranker input)
        candidates_multiplier: int = 3,
    ) -> None:
        self._embedder             = embedding_provider
        self._store                = vector_store
        self._score_threshold      = score_threshold
        self._llm                  = llm_service
        self._reranker             = reranker
        self._candidates_multiplier = candidates_multiplier

    async def retrieve(
        self,
        query:       str,
        limit:       int = 4,
        user_scopes: list[str] | None = None,
    ) -> list[KnowledgeChunk]:
        """Return the top *limit* chunks most relevant to *query*.

        Fetch `limit × candidates_multiplier` candidates from the DB,
        then rerank to get the true top-`limit` results.
        """
        if not query.strip():
            return []

        query  = _preprocess_query(query)
        scopes = user_scopes or []

        # Fetch more candidates when reranker is available — gives it better material
        fetch_limit = limit * self._candidates_multiplier if self._reranker else limit

        # ── Step 1: Embed with HyDE ────────────────────────────────────────────
        try:
            query_vector = await self._embed_with_hyde(query, task="query")
        except Exception as exc:
            logger.warning(
                "Embedding failed for query %r (%s) — falling back to BM25-only", query[:60], exc
            )
            if hasattr(self._store, "bm25_search"):
                results = await self._store.bm25_search(
                    query_text=query, limit=limit, user_scopes=scopes
                )
                return [KnowledgeChunk(source=r.source, text=r.text) for r in results]
            return []

        # ── Step 2: Hybrid search ──────────────────────────────────────────────
        if self._store.supports_hybrid:
            results = await self._store.hybrid_search(
                query_vector=query_vector,
                query_text=query,
                limit=fetch_limit,
                user_scopes=scopes,
            )
        else:
            results = await self._store.search(query_vector, limit=fetch_limit, user_scopes=scopes)
            results = [r for r in results if r.score >= self._score_threshold]

        if not results:
            return []

        # ── Step 3: Rerank ────────────────────────────────────────────────────
        candidates = [RankedChunk(source=r.source, text=r.text, score=r.score) for r in results]

        if self._reranker and len(candidates) > 1:
            candidates = await self._reranker.rerank(query, candidates)

        # Return top-`limit` after reranking
        return [KnowledgeChunk(source=c.source, text=c.text) for c in candidates[:limit]]

    # ── HyDE ──────────────────────────────────────────────────────────────────

    async def _embed_with_hyde(self, query: str, task: str = "document") -> list[float]:
        """Average query embedding with a LLM-generated hypothetical answer embedding.

        Moves the query vector closer to the document space, improving recall
        for short or vague queries. Falls back to plain query embedding on failure.
        """
        embed_fn = getattr(self._embedder, "embed_query", None) if task == "query" else None

        async def _embed(texts: list[str]) -> list[list[float]]:
            return await (embed_fn(texts) if embed_fn else self._embedder.embed(texts))

        if self._llm is None or not self._llm.enabled:
            return (await _embed([query]))[0]

        hypothesis = await self._expand_query(query)

        if hypothesis == query:
            return (await _embed([query]))[0]

        try:
            q_vecs = await _embed([query])
            h_vecs = await self._embedder.embed([hypothesis])
            q_vec, h_vec = q_vecs[0], h_vecs[0]
            averaged = [(q + h) / 2.0 for q, h in zip(q_vec, h_vec)]
            logger.debug("HyDE: averaged embeddings for query %r", query[:60])
            return averaged
        except Exception as exc:
            logger.warning("HyDE average failed (%s) — using plain query embedding", exc)
            return (await _embed([query]))[0]

    async def _expand_query(self, query: str) -> str:
        """Ask the LLM to write a 2-sentence hypothetical answer (HyDE technique)."""
        from app.models import ConversationTurn
        try:
            answer, _ = await self._llm.provider.generate(  # type: ignore[union-attr]
                system_prompt=(
                    "You are a banking policy expert. "
                    "Write a 2-sentence factual answer to the question as if quoting a policy document. "
                    "Be specific. No disclaimers or hedging."
                ),
                messages=[ConversationTurn(role="user", message=query)],
                temperature=0.0,
                max_tokens=80,
            )
            return answer.strip() if answer.strip() else query
        except Exception as exc:
            logger.debug("HyDE expansion failed (%s) — using original query", exc)
            return query
