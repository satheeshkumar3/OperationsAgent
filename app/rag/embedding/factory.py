from __future__ import annotations

from app.config import Settings
from app.rag.embedding.base import EmbeddingProvider


def create_embedding_provider(settings: Settings) -> EmbeddingProvider:
    """Instantiate the embedding provider specified in *settings*.

    Supported providers:
      - openai  : OpenAI text-embedding models (API-based)
      - gemini  : Google Gemini embedding models (API-based, supports task types)
      - local   : SentenceTransformer local models (GPU-accelerated, no API calls)

    All providers are wrapped with an LRU cache so repeated query embeddings
    don't incur extra API calls or redundant inference.

    Raises:
        ValueError: if an unsupported provider name is configured.
    """
    provider = settings.embedding_provider.lower()

    if provider == "openai":
        from app.rag.embedding.openai_provider import OpenAIEmbeddingProvider

        inner = OpenAIEmbeddingProvider(
            api_key=settings.llm_api_key,
            model=settings.embedding_model,
            dimensions=settings.embedding_dimensions,
            base_url=settings.llm_base_url or "https://api.openai.com",
        )

    elif provider == "gemini":
        from app.rag.embedding.gemini_provider import GeminiEmbeddingProvider

        inner = GeminiEmbeddingProvider(
            api_key=settings.gemini_api_key,
            model=settings.embedding_model,
            dimensions=settings.embedding_dimensions,
        )

    elif provider == "local":
        from app.rag.embedding.local_provider import LocalEmbeddingProvider

        inner = LocalEmbeddingProvider(
            model_name=settings.embedding_model,
            dimensions=settings.embedding_dimensions,
            device=getattr(settings, "embedding_device", "auto"),
        )

    else:
        raise ValueError(
            f"Unsupported EMBEDDING_PROVIDER='{settings.embedding_provider}'. "
            "Valid options: 'openai' | 'gemini' | 'local'. "
            "Set EMBEDDING_PROVIDER in your .env file."
        )

    if settings.embedding_cache_size > 0:
        from app.rag.embedding.caching_provider import CachingEmbeddingProvider

        return CachingEmbeddingProvider(inner=inner, max_size=settings.embedding_cache_size)

    return inner
