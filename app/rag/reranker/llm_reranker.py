from __future__ import annotations

import json
import logging
import re
from typing import TYPE_CHECKING

from app.rag.reranker.base import RankedChunk, Reranker

if TYPE_CHECKING:
    from app.services.llm_service import LlmService

logger = logging.getLogger(__name__)


class LlmReranker(Reranker):
    """LLM-based reranker (original implementation — kept as fallback).

    Asks the LLM to score each chunk 0-10 and reorders by score.
    Use when sentence-transformers is unavailable or as a fallback.

    Slower (~300ms) and less accurate than BGE, but requires no model download.
    """

    def __init__(self, llm_service: "LlmService", chunk_budget: int = 600) -> None:
        self._llm          = llm_service
        self._chunk_budget = chunk_budget

    @property
    def name(self) -> str:
        return "llm"

    async def rerank(
        self,
        query:  str,
        chunks: list[RankedChunk],
    ) -> list[RankedChunk]:
        if len(chunks) <= 1 or not self._llm.enabled:
            return chunks

        from app.models import ConversationTurn

        candidates = "\n\n".join(
            f"[{i}] {c.text[:self._chunk_budget]}"
            for i, c in enumerate(chunks)
        )
        prompt = (
            "Score each passage for relevance to the question (0-10, integer). "
            "Higher score = more directly answers the question. "
            "Respond ONLY with a JSON array: "
            '[{"index": 0, "score": 8}, ...]. No explanation.'
        )
        try:
            reply, _ = await self._llm.provider.generate(
                system_prompt=prompt,
                messages=[ConversationTurn(
                    role="user",
                    message=f"Question: {query}\n\nPassages:\n{candidates}",
                )],
                temperature=0.0,
                max_tokens=80,
            )
            clean      = re.sub(r"```[a-z]*\n?|```", "", reply.strip())
            scores_raw = json.loads(clean)
            score_map  = {item["index"]: float(item["score"]) for item in scores_raw}

            reranked = sorted(
                [RankedChunk(source=c.source, text=c.text,
                             score=score_map.get(i, 0.0))
                 for i, c in enumerate(chunks)],
                key=lambda x: x.score,
                reverse=True,
            )
            logger.debug("LlmReranker: reranked %d chunks", len(chunks))
            return reranked
        except Exception as exc:
            logger.debug("LlmReranker failed (%s) — using original order", exc)
            return chunks
