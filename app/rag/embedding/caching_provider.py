from __future__ import annotations

import hashlib
from collections import OrderedDict

from app.rag.embedding.base import EmbeddingProvider


class CachingEmbeddingProvider(EmbeddingProvider):
    """Wraps any EmbeddingProvider with an in-memory LRU cache.

    Query embeddings are cached by SHA-256 of the input text. Ingestion batches
    are handled correctly: uncached texts are forwarded to the inner provider in
    a single batched call, preserving the original ordering.
    """

    def __init__(self, inner: EmbeddingProvider, max_size: int = 512) -> None:
        self._inner = inner
        self._max_size = max_size
        self._cache: OrderedDict[str, list[float]] = OrderedDict()

    @property
    def dimensions(self) -> int:
        return self._inner.dimensions

    @property
    def provider_name(self) -> str:
        return self._inner.provider_name

    async def aclose(self) -> None:
        await self._inner.aclose()

    async def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []

        result: list[list[float] | None] = [None] * len(texts)
        uncached_indices: list[int] = []
        uncached_texts: list[str] = []

        for i, text in enumerate(texts):
            key = hashlib.sha256(text.encode()).hexdigest()
            if key in self._cache:
                self._cache.move_to_end(key)
                result[i] = self._cache[key]
            else:
                uncached_indices.append(i)
                uncached_texts.append(text)

        if uncached_texts:
            vectors = await self._inner.embed(uncached_texts)
            for idx, text, vector in zip(uncached_indices, uncached_texts, vectors):
                key = hashlib.sha256(text.encode()).hexdigest()
                self._cache[key] = vector
                self._cache.move_to_end(key)
                result[idx] = vector
                if len(self._cache) > self._max_size:
                    self._cache.popitem(last=False)  # evict least-recently-used

        return result  # type: ignore[return-value]
