from __future__ import annotations

from abc import ABC, abstractmethod


class EmbeddingProvider(ABC):
    """Contract that every embedding backend must satisfy."""

    @property
    @abstractmethod
    def dimensions(self) -> int:
        """Dimensionality of the embedding vectors produced by this provider."""

    @property
    @abstractmethod
    def provider_name(self) -> str:
        """Human-readable provider identifier (used in logs and health checks)."""

    @abstractmethod
    async def embed(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of strings.

        Args:
            texts: Non-empty list of strings to embed.

        Returns:
            List of float vectors, one per input string, each of length
            ``self.dimensions``.
        """

    async def aclose(self) -> None:
        """Release resources (e.g. HTTP connection pool). No-op by default."""
