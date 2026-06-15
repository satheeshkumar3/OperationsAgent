import logging

from app.config import Settings
from app.llm.anthropic_provider import AnthropicMessagesProvider
from app.llm.base import LlmProvider
from app.llm.openai_compatible_provider import OpenAiCompatibleProvider
from app.llm.openai_provider import OpenAiResponsesProvider

logger = logging.getLogger(__name__)


def create_llm_provider(settings: Settings) -> LlmProvider:
    """Instantiate the LLM provider from settings.

    Supported providers:
      - openai            : OpenAI Chat Completions API
      - anthropic         : Anthropic Messages API
      - openai-compatible : Any OpenAI-compatible endpoint (Ollama, Azure, etc.)

    Raises:
        ValueError: if provider is configured but required fields (api_key, model) are missing.
    """
    provider = settings.llm_provider.lower().strip()

    if provider == "openai":
        if not settings.llm_api_key or not settings.llm_model:
            raise ValueError(
                "LLM_PROVIDER=openai requires both LLM_API_KEY and LLM_MODEL to be set."
            )
        return OpenAiResponsesProvider(
            api_key=settings.llm_api_key,
            model_name=settings.llm_model,
            timeout_seconds=settings.backend_timeout_seconds,
        )

    if provider == "anthropic":
        if not settings.llm_api_key or not settings.llm_model:
            raise ValueError(
                "LLM_PROVIDER=anthropic requires both LLM_API_KEY and LLM_MODEL to be set."
            )
        return AnthropicMessagesProvider(
            api_key=settings.llm_api_key,
            model_name=settings.llm_model,
            timeout_seconds=settings.backend_timeout_seconds,
            anthropic_version=settings.anthropic_version,
        )

    if provider == "openai-compatible":
        if not settings.llm_api_key or not settings.llm_model or not settings.llm_base_url:
            raise ValueError(
                "LLM_PROVIDER=openai-compatible requires LLM_API_KEY, LLM_MODEL, and LLM_BASE_URL."
            )
        return OpenAiCompatibleProvider(
            base_url=settings.llm_base_url,
            api_key=settings.llm_api_key,
            model_name=settings.llm_model,
            timeout_seconds=settings.backend_timeout_seconds,
        )

    raise ValueError(
        f"Unsupported LLM_PROVIDER='{settings.llm_provider}'. "
        "Valid options: 'openai' | 'anthropic' | 'openai-compatible'. "
        "Set LLM_PROVIDER in your .env file."
    )


def _build_provider(
    provider: str,
    api_key: str,
    model: str,
    base_url: str = "",
    timeout: float = 10.0,
    anthropic_version: str = "2023-06-01",
) -> LlmProvider:
    """Build a provider instance from raw parameters (used for fallback config)."""
    if provider == "openai":
        return OpenAiResponsesProvider(api_key=api_key, model_name=model, timeout_seconds=timeout)
    if provider == "anthropic":
        return AnthropicMessagesProvider(
            api_key=api_key, model_name=model,
            timeout_seconds=timeout, anthropic_version=anthropic_version,
        )
    if provider == "openai-compatible":
        if not base_url:
            raise ValueError("FALLBACK_LLM_BASE_URL required for openai-compatible provider")
        return OpenAiCompatibleProvider(base_url=base_url, api_key=api_key, model_name=model, timeout_seconds=timeout)
    raise ValueError(f"Unsupported fallback provider: {provider!r}")
