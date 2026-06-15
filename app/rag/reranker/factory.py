from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from app.rag.reranker.base import Reranker

if TYPE_CHECKING:
    from app.config import Settings
    from app.services.llm_service import LlmService

logger = logging.getLogger(__name__)


def create_reranker(
    settings: "Settings",
    llm_service: "LlmService | None" = None,
) -> Reranker | None:
    """Instantiate the configured reranker.

    RERANKER_TYPE:
      bge  — BGE cross-encoder (recommended, local, free)
      llm  — LLM-based scoring (original, no model download needed)
      none — disabled (use RRF order from retrieval)

    Returns None when RERANKER_TYPE=none or on configuration error.
    """
    rtype = getattr(settings, "reranker_type", "bge").lower().strip()

    if rtype == "none" or not rtype:
        logger.info("Reranker: disabled (RERANKER_TYPE=none)")
        return None

    if rtype == "bge":
        try:
            from app.rag.reranker.bge_reranker import BgeReranker
            model_name = getattr(settings, "reranker_model", "BAAI/bge-reranker-v2-m3")
            batch_size = getattr(settings, "reranker_batch_size", 32)
            device     = getattr(settings, "reranker_device", "auto")
            reranker   = BgeReranker(model_name=model_name, batch_size=batch_size, device=device)
            logger.info("Reranker: BGE cross-encoder (%s)", model_name)
            return reranker
        except ImportError as exc:
            logger.warning(
                "BgeReranker unavailable (%s) — falling back to LLM reranker", exc
            )
            rtype = "llm"   # cascade to LLM fallback

    if rtype == "llm":
        if llm_service is None:
            logger.warning("Reranker: LLM reranker requested but no llm_service provided — disabled")
            return None
        from app.rag.reranker.llm_reranker import LlmReranker
        logger.info("Reranker: LLM-based (fallback)")
        return LlmReranker(llm_service=llm_service)

    logger.warning("Reranker: unknown RERANKER_TYPE=%r — disabled", rtype)
    return None
