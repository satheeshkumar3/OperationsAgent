import json
import logging
from typing import AsyncIterator

import httpx

from app.llm.base import LlmProvider, LlmUnavailableError
from app.models import ConversationTurn

logger = logging.getLogger(__name__)


class OpenAiResponsesProvider(LlmProvider):
    provider_name = "openai"

    def __init__(self, api_key: str, model_name: str, timeout_seconds: float) -> None:
        self.model_name = model_name
        self._client = httpx.AsyncClient(
            base_url="https://api.openai.com",
            timeout=timeout_seconds,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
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
            "messages": [
                {"role": "system", "content": system_prompt},
                *[
                    {"role": m.role if m.role != "agent" else "assistant", "content": m.message}
                    for m in messages
                ],
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        try:
            response = await self._client.post("/v1/chat/completions", json=payload)
            response.raise_for_status()
            body = response.json()
        except httpx.HTTPStatusError as exc:
            logger.error("OpenAI API error %s: %s", exc.response.status_code, exc.response.text)
            raise LlmUnavailableError(f"OpenAI returned {exc.response.status_code}") from exc
        except httpx.RequestError as exc:
            logger.error("OpenAI request failed: %s", exc)
            raise LlmUnavailableError(f"OpenAI request failed: {exc}") from exc

        text = body.get("choices", [{}])[0].get("message", {}).get("content", "").strip()
        tokens = body.get("usage", {}).get("total_tokens", 0)
        return text, tokens

    async def stream_generate(
        self,
        system_prompt: str,
        messages: list[ConversationTurn],
        temperature: float,
        max_tokens: int,
    ) -> AsyncIterator[str]:
        """Stream text tokens from the OpenAI Chat Completions API (SSE)."""
        payload = {
            "model": self.model_name,
            "messages": [
                {"role": "system", "content": system_prompt},
                *[
                    {"role": m.role if m.role != "agent" else "assistant", "content": m.message}
                    for m in messages
                ],
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": True,
        }
        try:
            async with self._client.stream("POST", "/v1/chat/completions", json=payload) as response:
                response.raise_for_status()
                async for line in response.aiter_lines():
                    if not line.startswith("data: "):
                        continue
                    data_str = line[6:]
                    if data_str == "[DONE]":
                        break
                    try:
                        event = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue
                    text = event.get("choices", [{}])[0].get("delta", {}).get("content", "")
                    if text:
                        yield text
        except httpx.HTTPStatusError as exc:
            logger.error("OpenAI stream error %s: %s", exc.response.status_code, exc.response.text)
            raise LlmUnavailableError(f"OpenAI returned {exc.response.status_code}") from exc
        except httpx.RequestError as exc:
            logger.error("OpenAI stream request failed: %s", exc)
            raise LlmUnavailableError(f"OpenAI stream request failed: {exc}") from exc
