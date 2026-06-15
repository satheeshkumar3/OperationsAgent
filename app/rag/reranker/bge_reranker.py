from __future__ import annotations

import asyncio
import logging
import os
from typing import TYPE_CHECKING

from app.rag.reranker.base import RankedChunk, Reranker

if TYPE_CHECKING:
    pass

logger = logging.getLogger(__name__)

# BGE reranker — best open-source cross-encoder, multilingual, ~568MB
_DEFAULT_MODEL  = "BAAI/bge-reranker-v2-m3"
_DEFAULT_DEVICE = "auto"  # "auto" = CUDA if available, else CPU


def _resolve_device(device: str) -> str:
    """Resolve "auto" to "cuda" or "cpu" depending on what's available."""
    if device != "auto":
        return device
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


class BgeReranker(Reranker):
    """BGE cross-encoder reranker (BAAI/bge-reranker-v2-m3).

    Reads the query and each chunk TOGETHER in one forward pass,
    producing a true relevance score rather than a similarity score.
    This gives significantly better ranking than bi-encoder cosine similarity.

    Model is loaded lazily on first call and cached in memory for the
    process lifetime. Download happens once from HuggingFace Hub;
    subsequent starts use the local cache (HF_HOME / SENTENCE_TRANSFORMERS_HOME).

    Falls back to original order on any failure — retrieval is never blocked.
    """

    def __init__(
        self,
        model_name: str = _DEFAULT_MODEL,
        device:     str = _DEFAULT_DEVICE,
        batch_size: int = 32,
    ) -> None:
        self._model_name = model_name
        self._device     = _resolve_device(device)
        self._batch_size = batch_size
        self._model      = None   # loaded lazily on first rerank call
        logger.info("BgeReranker: will use device=%s", self._device)

    @property
    def name(self) -> str:
        return f"bge:{self._model_name}"

    def _load_model(self):
        """Load the CrossEncoder model. Runs in a thread pool (blocking I/O)."""
        if self._model is not None:
            return self._model

        try:
            from sentence_transformers import CrossEncoder  # type: ignore[import]
        except ImportError as exc:
            raise ImportError(
                "sentence-transformers is required for BGE reranker. "
                "It is listed in requirements.txt — check your installation."
            ) from exc

        logger.info(
            "BgeReranker: loading model %r on %s (first call — may take a moment)...",
            self._model_name, self._device,
        )
        self._model = CrossEncoder(
            self._model_name,
            device=self._device,
            # Suppress HuggingFace progress bars in production logs
            trust_remote_code=False,
        )
        logger.info("BgeReranker: model loaded ✓")
        return self._model

    def _predict_sync(self, pairs: list[tuple[str, str]]) -> list[float]:
        """Run cross-encoder inference synchronously (called from thread pool)."""
        model  = self._load_model()
        scores = model.predict(
            pairs,
            batch_size=self._batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return scores.tolist()

    async def rerank(
        self,
        query:  str,
        chunks: list[RankedChunk],
    ) -> list[RankedChunk]:
        """Rerank chunks using BGE cross-encoder.

        Offloads CPU inference to a thread pool so the async event loop
        stays unblocked. Typical latency: 15-25ms for 4-8 chunks on CPU.
        Falls back to original order on any error.
        """
        if len(chunks) <= 1:
            return chunks

        pairs = [(query, c.text) for c in chunks]

        try:
            scores: list[float] = await asyncio.to_thread(
                self._predict_sync, pairs
            )
        except Exception as exc:
            logger.warning(
                "BgeReranker inference failed (%s) — returning original order", exc
            )
            return chunks

        reranked = sorted(
            [RankedChunk(source=c.source, text=c.text, score=s)
             for c, s in zip(chunks, scores)],
            key=lambda x: x.score,
            reverse=True,
        )

        if logger.isEnabledFor(logging.DEBUG):
            top = reranked[0]
            logger.debug(
                "BgeReranker: top chunk score=%.4f source=%s query=%r",
                top.score, top.source, query[:60],
            )

        return reranked
