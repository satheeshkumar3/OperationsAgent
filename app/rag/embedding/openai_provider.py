from __future__ import annotations

import httpx

from app.rag.embedding.base import EmbeddingProvider


class OpenAIEmbeddingProvider(EmbeddingProvider):
    """Calls the OpenAI embeddings API with a persistent HTTP connection pool."""

    def __init__(
        self,
        api_key: str,
        model: str = "text-embedding-3-small",
        dimensions: int = 1536,
        base_url: str = "https://api.openai.com",
        timeout_seconds: float = 30.0,
    ) -> None:
        self._model = model
        self._dimensions = dimensions
        self._client = httpx.AsyncClient(
            base_url=base_url.rstrip("/"),
            timeout=timeout_seconds,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
        )

    @property
    def dimensions(self) -> int:
        return self._dimensions

    @property
    def provider_name(self) -> str:
        return "openai"

    async def aclose(self) -> None:
        await self._client.aclose()

    async def embed(self, texts: list[str]) -> list[list[float]]:
        """Embed *texts* in a single batched API call."""
        if not texts:
            return []

        payload: dict = {"model": self._model, "input": texts}
        # text-embedding-3-* supports explicit dimension reduction.
        if self._model.startswith("text-embedding-3"):
            payload["dimensions"] = self._dimensions

        response = await self._client.post("/v1/embeddings", json=payload)
        response.raise_for_status()
        data = response.json()

        # API returns objects sorted by index; preserve that order.
        items = sorted(data["data"], key=lambda obj: obj["index"])
        return [item["embedding"] for item in items]
