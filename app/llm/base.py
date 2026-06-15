from abc import ABC, abstractmethod
from typing import AsyncIterator

from app.models import ConversationTurn


class LlmUnavailableError(Exception):
    """Raised when the LLM provider is unreachable or returns an error."""


class LlmProvider(ABC):
    provider_name: str
    model_name: str | None

    @property
    @abstractmethod
    def enabled(self) -> bool:
        pass

    @abstractmethod
    async def generate(
        self,
        system_prompt: str,
        messages: list[ConversationTurn],
        temperature: float,
        max_tokens: int,
    ) -> tuple[str, int]:
        """Return (reply_text, tokens_used)."""
        pass

    async def stream_generate(
        self,
        system_prompt: str,
        messages: list[ConversationTurn],
        temperature: float,
        max_tokens: int,
    ) -> AsyncIterator[str]:
        """Yield text tokens as they are generated.

        Default implementation calls generate() and yields the full reply as a
        single chunk — providers that support native streaming should override this.
        """
        text, _ = await self.generate(system_prompt, messages, temperature, max_tokens)
        if text:
            yield text

    async def aclose(self) -> None:
        """Release resources (e.g. HTTP connection pool). No-op by default."""
