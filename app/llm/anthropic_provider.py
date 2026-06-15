import json
import logging
from typing import AsyncIterator

import httpx

from app.llm.base import LlmProvider, LlmUnavailableError
from app.models import ConversationTurn

logger = logging.getLogger(__name__)


class AnthropicMessagesProvider(LlmProvider):
    provider_name = "anthropic"

    def __init__(
        self,
        api_key: str,
        model_name: str,
        timeout_seconds: float,
        anthropic_version: str,
    ) -> None:
        self.model_name = model_name
        self._client = httpx.AsyncClient(
            base_url="https://api.anthropic.com",
            timeout=timeout_seconds,
            headers={
                "x-api-key": api_key,
                "anthropic-version": anthropic_version,
                "content-type": "application/json",
            },
        )

    @property
    def enabled(self) -> bool:
        return bool(self.model_name)

    async def aclose(self) -> None:
        await self._client.aclose()

    async def generate(
        self,
        system_prompt: str,
        messages: list[ConversationTurn],
        temperature: float,
        max_tokens: int,
    ) -> tuple[str, int]:
        payload = {
            "model": self.model_name,
            "system": system_prompt,
            "messages": [
                {"role": m.role if m.role != "agent" else "assistant", "content": m.message}
                for m in messages
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        try:
            response = await self._client.post("/v1/messages", json=payload)
            response.raise_for_status()
            body = response.json()
        except httpx.HTTPStatusError as exc:
            logger.error("Anthropic API error %s: %s", exc.response.status_code, exc.response.text)
            raise LlmUnavailableError(f"Anthropic returned {exc.response.status_code}") from exc
        except httpx.RequestError as exc:
            logger.error("Anthropic request failed: %s", exc)
            raise LlmUnavailableError(f"Anthropic request failed: {exc}") from exc

        text_parts = [
            item.get("text", "").strip()
            for item in body.get("content", [])
            if item.get("type") == "text" and item.get("text")
        ]
        text = " ".join(part for part in text_parts if part).strip()
        usage = body.get("usage", {})
        tokens = usage.get("input_tokens", 0) + usage.get("output_tokens", 0)
        return text, tokens

    async def stream_generate(
        self,
        system_prompt: str,
        messages: list[ConversationTurn],
        temperature: float,
        max_tokens: int,
    ) -> AsyncIterator[str]:
        """Stream text tokens from the Anthropic Messages API (SSE)."""
        payload = {
            "model": self.model_name,
            "system": system_prompt,
            "messages": [
                {"role": m.role if m.role != "agent" else "assistant", "content": m.message}
                for m in messages
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": True,
        }
        try:
            async with self._client.stream("POST", "/v1/messages", json=payload) as response:
                response.raise_for_status()
                async for line in response.aiter_lines():
                    if not line.startswith("data: "):
                        continue
                    try:
                        event = json.loads(line[6:])
                    except json.JSONDecodeError:
                        continue
                    if event.get("type") == "content_block_delta":
                        delta = event.get("delta", {})
                        if delta.get("type") == "text_delta":
                            text = delta.get("text", "")
                            if text:
                                yield text
        except httpx.HTTPStatusError as exc:
            logger.error("Anthropic stream error %s: %s", exc.response.status_code, exc.response.text)
            raise LlmUnavailableError(f"Anthropic returned {exc.response.status_code}") from exc
        except httpx.RequestError as exc:
            logger.error("Anthropic stream request failed: %s", exc)
            raise LlmUnavailableError(f"Anthropic stream request failed: {exc}") from exc
