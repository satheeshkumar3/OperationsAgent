from __future__ import annotations

import asyncio

from app.rag.embedding.base import EmbeddingProvider


class LocalEmbeddingProvider(EmbeddingProvider):
    """Wraps a SentenceTransformer model for CPU/GPU inference."""

    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        dimensions: int = 384,
        device: str = "auto",
    ) -> None:
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore[import]
        except ImportError as exc:
            raise ImportError(
                "sentence-transformers is not installed. "
                "Run: pip install sentence-transformers"
            ) from exc

        # Resolve "auto" to "cuda" or "cpu"
        resolved_device = self._resolve_device(device)
        self._model = SentenceTransformer(model_name, device=resolved_device)
        self._dimensions = dimensions
        self._model_name = model_name

    @staticmethod
    def _resolve_device(device: str) -> str:
        """Resolve 'auto' to 'cuda' or 'cpu' depending on available hardware."""
        if device != "auto":
            return device
        try:
            import torch
            return "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            return "cpu"

    @property
    def dimensions(self) -> int:
        return self._dimensions

    @property
    def provider_name(self) -> str:
        return "local"

    async def embed(self, texts: list[str]) -> list[list[float]]:
        """Encode *texts* via SentenceTransformer, off-loaded to a thread pool."""
        if not texts:
            return []
        embeddings = await asyncio.to_thread(
            self._model.encode, texts, normalize_embeddings=True
        )
        return [vec.tolist() for vec in embeddings]
