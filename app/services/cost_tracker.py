from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

# ── Per-provider token pricing (USD per 1M tokens, as of 2026) ───────────────
# Update these when providers change pricing.
# Source: provider pricing pages.

_PRICING: dict[str, dict[str, float]] = {
    # provider_name → {input_per_1m, output_per_1m}
    "openai": {
        "gpt-4o":          {"input": 2.50,  "output": 10.00},
        "gpt-4o-mini":     {"input": 0.15,  "output": 0.60},
        "gpt-4-turbo":     {"input": 10.00, "output": 30.00},
        "default":         {"input": 2.50,  "output": 10.00},
    },
    "anthropic": {
        "claude-3-5-sonnet-20241022": {"input": 3.00,  "output": 15.00},
        "claude-3-5-haiku-20241022":  {"input": 0.80,  "output": 4.00},
        "claude-3-opus-20240229":     {"input": 15.00, "output": 75.00},
        "default":                    {"input": 3.00,  "output": 15.00},
    },
    "gemini": {
        "gemini-2.5-flash":  {"input": 0.075, "output": 0.30},
        "gemini-2.0-flash":  {"input": 0.075, "output": 0.30},
        "gemini-1.5-flash":  {"input": 0.075, "output": 0.30},
        "gemini-2.5-pro":    {"input": 1.25,  "output": 10.00},
        "default":           {"input": 0.075, "output": 0.30},
    },
    # openai-compatible uses Gemini endpoint — same pricing as gemini
    "openai-compatible": {
        "gemini-2.0-flash": {"input": 0.075, "output": 0.30},
        "gemini-2.5-flash": {"input": 0.075, "output": 0.30},
        "default":          {"input": 0.075, "output": 0.30},
    },
}

# Gemini embedding-001 pricing: $0.00 free tier / $0.0001 per 1K chars paid
_EMBEDDING_COST_PER_1M_CHARS = {
    "gemini":  0.10,   # $0.10 per 1M chars ≈ $0.025 per 1M tokens
    "openai":  0.02,   # text-embedding-3-small: $0.02 per 1M tokens
    "default": 0.02,
}


def calculate_llm_cost(
    provider: str,
    model: str,
    input_tokens: int,
    output_tokens: int | None = None,
) -> float:
    """Calculate approximate USD cost for an LLM call.

    When output_tokens is None (most callers only have total tokens),
    assumes 80/20 input/output split as a rough approximation.
    """
    provider = (provider or "").lower()
    model    = (model or "").lower()

    provider_prices = _PRICING.get(provider, _PRICING.get("openai-compatible", {}))

    # Try exact model match, then prefix match, then default
    prices = provider_prices.get(model)
    if not prices:
        for key in provider_prices:
            if key != "default" and model.startswith(key):
                prices = provider_prices[key]
                break
    if not prices:
        prices = provider_prices.get("default", {"input": 2.50, "output": 10.00})

    if output_tokens is None:
        # Estimate: 80% input, 20% output
        input_tokens_est  = int(input_tokens * 0.80)
        output_tokens_est = int(input_tokens * 0.20)
    else:
        input_tokens_est  = input_tokens
        output_tokens_est = output_tokens

    input_cost  = (input_tokens_est  / 1_000_000) * prices["input"]
    output_cost = (output_tokens_est / 1_000_000) * prices["output"]
    return round(input_cost + output_cost, 8)


def calculate_embedding_cost(provider: str, char_count: int) -> float:
    """Approximate embedding cost in USD."""
    provider = (provider or "").lower()
    rate = _EMBEDDING_COST_PER_1M_CHARS.get(provider, _EMBEDDING_COST_PER_1M_CHARS["default"])
    return round((char_count / 1_000_000) * rate, 8)
