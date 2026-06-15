from __future__ import annotations

import httpx

from app.rag.embedding.base import EmbeddingProvider

_GEMINI_EMBED_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:batchEmbedContents"

# Gemini task types — using the right one improves retrieval quality
_TASK_DOCUMENT = "RETRIEVAL_DOCUMENT"
_TASK_QUERY    = "RETRIEVAL_QUERY"


class GeminiEmbeddingProvider(EmbeddingProvider):
    """Google Gemini embedding API (gemini-embedding-001 or text-embedding-004).

    Uses RETRIEVAL_DOCUMENT for ingestion and RETRIEVAL_QUERY for search queries,
    which improves retrieval accuracy over a single generic task type.

    Args:
        api_key:    Google AI Studio or Vertex AI API key.
        model:      Model name, e.g. 'gemini-embedding-001' or 'text-embedding-004'.
        dimensions: Output dimensions. gemini-embedding-001 supports up to 3072.
    """

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-embedding-001",
        dimensions: int = 3072,
        timeout_seconds: float = 30.0,
    ) -> None:
        self._model = model
        self._dimensions = dimensions
        self._url = _GEMINI_EMBED_URL.format(model=model)
        self._client = httpx.AsyncClient(
            timeout=timeout_seconds,
            params={"key": api_key},
            headers={"Content-Type": "application/json"},
        )

    @property
    def dimensions(self) -> int:
        return self._dimensions

    @property
    def provider_name(self) -> str:
        return "gemini"

    async def aclose(self) -> None:
        await self._client.aclose()

    async def embed(
        self,
        texts: list[str],
        task_type: str = _TASK_DOCUMENT,
    ) -> list[list[float]]:
        """Embed *texts* using the Gemini batchEmbedContents API.

        Args:
            texts:      Batch of strings to embed.
            task_type:  RETRIEVAL_DOCUMENT for ingestion, RETRIEVAL_QUERY for search.
        """
        if not texts:
            return []

        requests = [
            {
                "model": f"models/{self._model}",
                "content": {"parts": [{"text": t}]},
                "taskType": task_type,
                "outputDimensionality": self._dimensions,
            }
            for t in texts
        ]

        response = await self._client.post(
            self._url,
            json={"requests": requests},
        )
        response.raise_for_status()
        data = response.json()

        return [item["values"] for item in data["embeddings"]]

    async def embed_query(self, texts: list[str]) -> list[list[float]]:
        """Embed search queries — uses RETRIEVAL_QUERY task type for better accuracy."""
        return await self.embed(texts, task_type=_TASK_QUERY)
