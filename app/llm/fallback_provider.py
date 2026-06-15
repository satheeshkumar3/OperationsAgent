from __future__ import annotations

import logging
from typing import AsyncIterator

from app.llm.base import LlmProvider, LlmUnavailableError
from app.models import ConversationTurn

logger = logging.getLogger(__name__)


class FallbackLlmProvider(LlmProvider):
    """Wraps a primary + optional fallback LLM provider.

    On LlmUnavailableError from the primary, transparently retries on the
    fallback. If the fallback also fails, raises LlmUnavailableError.

    Callers never need to know about the failover — it is fully transparent.
    """

    def __init__(
        self,
        primary: LlmProvider,
        fallback: LlmProvider | None = None,
    ) -> None:
        self._primary  = primary
        self._fallback = fallback
        self._using_fallback = False  # tracks current active provider for logging

    @property
    def provider_name(self) -> str:
        return self._primary.provider_name

    @property
    def model_name(self) -> str | None:
        return self._primary.model_name

    @property
    def enabled(self) -> bool:
        return self._primary.enabled or (
            self._fallback is not None and self._fallback.enabled
        )

    async def generate(
        self,
        system_prompt: str,
        messages: list[ConversationTurn],
        temperature: float,
        max_tokens: int,
    ) -> tuple[str, int]:
        try:
            result = await self._primary.generate(
                system_prompt, messages, temperature, max_tokens
            )
            if self._using_fallback:
                logger.info("Primary LLM recovered — switching back from fallback")
                self._using_fallback = False
            return result
        except LlmUnavailableError as primary_exc:
            if self._fallback is None or not self._fallback.enabled:
                raise

            if not self._using_fallback:
                logger.warning(
                    "Primary LLM unavailable (%s) — failing over to %s/%s",
                    primary_exc,
                    self._fallback.provider_name,
                    self._fallback.model_name,
                )
                self._using_fallback = True

            try:
                return await self._fallback.generate(
                    system_prompt, messages, temperature, max_tokens
                )
            except LlmUnavailableError as fallback_exc:
                logger.error(
                    "Both primary and fallback LLM unavailable. Primary: %s. Fallback: %s",
                    primary_exc, fallback_exc,
                )
                raise LlmUnavailableError(
                    f"Both LLM providers unavailable. Primary: {primary_exc}. "
                    f"Fallback: {fallback_exc}"
                ) from fallback_exc

    async def stream_generate(
        self,
        system_prompt: str,
        messages: list[ConversationTurn],
        temperature: float,
        max_tokens: int,
    ) -> AsyncIterator[str]:
        try:
            async for token in self._primary.stream_generate(
                system_prompt, messages, temperature, max_tokens
            ):
                yield token
        except LlmUnavailableError as exc:
            if self._fallback is None or not self._fallback.enabled:
                raise
            logger.warning("Primary LLM stream failed (%s) — using fallback", exc)
            async for token in self._fallback.stream_generate(
                system_prompt, messages, temperature, max_tokens
            ):
                yield token

    async def aclose(self) -> None:
        await self._primary.aclose()
        if self._fallback is not None:
            await self._fallback.aclose()
