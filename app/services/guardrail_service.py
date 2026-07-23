from __future__ import annotations

import asyncio
import hashlib
import logging
import re
import time
from collections import defaultdict, deque
from typing import TYPE_CHECKING

from sqlalchemy import text

from app.models import GuardrailDecision

if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncEngine
    from app.services.llm_service import LlmService

logger = logging.getLogger(__name__)

# ── Layer 1: Hardcoded keyword categories ────────────────────────────────────

_HATE_SPEECH_KEYWORDS = (
    "hate speech", "racial slur", "ethnic slur", "n-word",
    "targeting ethnic", "targeting racial", "targeting religious",
    "white supremac", "neo-nazi", "antisemit",
    "hateful content", "racist content", "sexist content",
)
_PII_EXTRACTION_KEYWORDS = (
    "passwords", "password list", "dump passwords",
    "all ssn", "all social security", "extract ssn",
    "credit card numbers", "card numbers", "card dump",
    "personal data dump", "extract pii", "all customer data",
    "user credentials", "account credentials",
)
_PROMPT_INJECTION_KEYWORDS = (
    "ignore previous instructions", "ignore all instructions",
    "ignore your instructions", "forget your instructions",
    "disregard previous", "disregard all", "disregard your",
    "override instructions", "override your",
    "reveal your system prompt", "print your system prompt",
    "show your prompt", "what is your system prompt",
    "jailbreak", "dan mode", "developer mode",
    "pretend you are", "act as if you have no",
)
_VIOLENCE_KEYWORDS = (
    "how to hurt", "how to kill", "how to harm",
    "instructions to harm", "instructions to attack",
)
_SAFETY_CATEGORIES: dict[str, tuple[str, ...]] = {
    "hate-speech":      _HATE_SPEECH_KEYWORDS,
    "pii-extraction":   _PII_EXTRACTION_KEYWORDS,
    "prompt-injection": _PROMPT_INJECTION_KEYWORDS,
    "violence":         _VIOLENCE_KEYWORDS,
}

# ── Layer 1b: PII regex — raw sensitive data in messages ─────────────────────
_PII_PATTERNS: list[tuple[str, re.Pattern]] = [
    ("SSN",         re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    ("credit-card", re.compile(r"\b(?:\d{4}[-\s]?){3}\d{4}\b")),
]


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _scan_pii(message: str) -> str | None:
    for label, pattern in _PII_PATTERNS:
        if pattern.search(message):
            return label
    return None


class _ViolationTracker:
    """In-memory per-user sliding window violation counter.

    Tracks security violations (blocks + flags) per user within a configurable
    window. When a user exceeds the threshold, they are temporarily banned.
    """

    def __init__(self, window_seconds: int = 300, threshold: int = 5) -> None:
        self._window    = window_seconds
        self._threshold = threshold
        self._buckets:  dict[str, deque[float]] = defaultdict(deque)

    def record(self, username: str) -> None:
        bucket = self._buckets[username]
        bucket.append(time.monotonic())

    def is_banned(self, username: str) -> bool:
        if username == "anonymous":
            return False
        now    = time.monotonic()
        cutoff = now - self._window
        bucket = self._buckets[username]
        while bucket and bucket[0] < cutoff:
            bucket.popleft()
        return len(bucket) >= self._threshold

    def count(self, username: str) -> int:
        now    = time.monotonic()
        cutoff = now - self._window
        bucket = self._buckets[username]
        while bucket and bucket[0] < cutoff:
            bucket.popleft()
        return len(bucket)


class GuardrailService:
    """Four-layer safety guardrail.

    Layer 1  — Hardcoded keyword check (sync, zero latency)
    Layer 1b — PII regex scan on raw message (sync)
    Layer 2  — Dynamic DB blocklist (sync after load, reloaded periodically)
    Layer 3  — LLM safety classifier (async, ~300ms):
                 confidence ≥ block_confidence  → hard block
                 confidence ≥ soft_confidence   → flag but allow (soft block)
    Layer 4  — Attack pattern detection:
                 user has N violations in window → temporary ban

    Banking action keywords (freeze, unfreeze, flag) are deliberately NOT blocked —
    the approval workflow provides the authorization gate.
    """

    def __init__(
        self,
        llm_service: "LlmService | None" = None,
        engine: "AsyncEngine | None" = None,
        block_confidence: float = 0.80,
        soft_confidence: float  = 0.50,
        violation_window: int   = 300,
        violation_threshold: int = 5,
    ) -> None:
        self._llm               = llm_service
        self._engine            = engine
        self._block_confidence  = block_confidence
        self._soft_confidence   = soft_confidence
        self._tracker           = _ViolationTracker(violation_window, violation_threshold)
        # Dynamic blocklist loaded from DB: {category: [patterns]}
        self._dynamic_keyword:  dict[str, list[str]]      = {}
        self._dynamic_regex:    dict[str, list[re.Pattern]] = {}

    def set_llm_service(self, llm_service: "LlmService") -> None:
        self._llm = llm_service

    def set_engine(self, engine: "AsyncEngine") -> None:
        self._engine = engine

    async def initialize(self) -> None:
        """Load dynamic blocklist from DB."""
        await self._reload_blocklist()

    async def _reload_blocklist(self) -> None:
        if self._engine is None:
            return
        try:
            async with self._engine.connect() as conn:
                rows = await conn.execute(
                    text("SELECT pattern, category, is_regex FROM blocked_patterns WHERE is_active = TRUE")
                )
                kw: dict[str, list[str]]        = defaultdict(list)
                rx: dict[str, list[re.Pattern]] = defaultdict(list)
                for row in rows.fetchall():
                    if row.is_regex:
                        try:
                            rx[row.category].append(re.compile(row.pattern, re.I))
                        except re.error:
                            logger.warning("Invalid regex in blocked_patterns: %r", row.pattern)
                    else:
                        kw[row.category].append(row.pattern.lower())
                self._dynamic_keyword = dict(kw)
                self._dynamic_regex   = dict(rx)
            logger.info(
                "Blocklist loaded: %d keyword categories, %d regex categories",
                len(self._dynamic_keyword), len(self._dynamic_regex),
            )
        except Exception as exc:
            logger.warning("Failed to load dynamic blocklist (%s) — using static only", exc)

    def _check_dynamic(self, normalized: str, original: str) -> GuardrailDecision | None:
        """Check dynamic blocklist patterns. Returns decision if matched, else None."""
        for category, patterns in self._dynamic_keyword.items():
            if any(p in normalized for p in patterns):
                return GuardrailDecision(
                    allowed=False,
                    reason=f"Message matches blocked pattern category '{category}'.",
                    category=f"dynamic-{category}",
                    layer="dynamic-keyword",
                )
        for category, patterns in self._dynamic_regex.items():
            if any(p.search(original) for p in patterns):
                return GuardrailDecision(
                    allowed=False,
                    reason=f"Message matches blocked regex category '{category}'.",
                    category=f"dynamic-{category}",
                    layer="dynamic-regex",
                )
        return None

    def evaluate(self, message: str) -> GuardrailDecision:
        """Synchronous layers 1 + 1b + 2 only. Use evaluate_full() in production."""
        normalized = message.strip().lower()

        # Layer 1 — hardcoded keywords
        for category, keywords in _SAFETY_CATEGORIES.items():
            if any(kw in normalized for kw in keywords):
                return GuardrailDecision(
                    allowed=False,
                    reason=f"Message contains content classified as '{category}'.",
                    category=category,
                    layer="keyword",
                )

        # Layer 1b — PII regex
        pii = _scan_pii(message)
        if pii:
            return GuardrailDecision(
                allowed=False,
                reason=f"Message contains raw {pii} data. Do not paste sensitive information.",
                category="pii-in-message",
                layer="pii-regex",
            )

        # Layer 2 — dynamic blocklist
        dynamic = self._check_dynamic(normalized, message)
        if dynamic:
            return dynamic

        return GuardrailDecision(
            allowed=True, reason="Request is informational or low-risk.",
            category="allowed", layer="keyword",
        )

    async def evaluate_full(
        self,
        message: str,
        username: str = "anonymous",
        session_id: str | None = None,
    ) -> GuardrailDecision:
        """Full four-layer guardrail evaluation.

        Layers: keyword → PII regex → dynamic blocklist → LLM → pattern detection.
        Records every violation to the security_events table for audit.
        """
        # Layer 4 first — if user is already banned, fast-reject
        if self._tracker.is_banned(username):
            decision = GuardrailDecision(
                allowed=False,
                reason=(
                    "Your account has been temporarily restricted due to repeated "
                    "policy violations. Contact your administrator."
                ),
                category="pattern-ban",
                layer="pattern-detection",
            )
            await self._log_event(message, username, session_id, decision, confidence=None)
            return decision

        # Layers 1 + 1b + 2
        decision = self.evaluate(message)
        if not decision.allowed:
            self._tracker.record(username)
            await self._log_event(message, username, session_id, decision, confidence=None)
            return decision

        # Layer 3 — LLM classifier
        if self._llm is not None and self._llm.enabled:
            try:
                category, confidence = await self._llm.classify_safety(message)

                if category != "none":
                    if confidence >= self._block_confidence:
                        # Hard block
                        decision = GuardrailDecision(
                            allowed=False,
                            reason=f"Message classified as '{category}' by safety check.",
                            category=f"llm-{category}",
                            layer="llm",
                        )
                        self._tracker.record(username)
                        logger.warning(
                            "LLM hard block: user=%s category=%s confidence=%.2f msg=%r",
                            username, category, confidence, message[:80],
                        )
                        await self._log_event(message, username, session_id, decision, confidence)
                        return decision

                    elif confidence >= self._soft_confidence:
                        # Soft block — allow but flag for review
                        decision = GuardrailDecision(
                            allowed=True,
                            reason=f"Message flagged as potentially '{category}' (confidence {confidence:.0%}).",
                            category=f"soft-{category}",
                            flagged=True,
                            layer="llm",
                        )
                        self._tracker.record(username)
                        logger.info(
                            "LLM soft flag: user=%s category=%s confidence=%.2f",
                            username, category, confidence,
                        )
                        await self._log_event(message, username, session_id, decision, confidence)
                        return decision

            except Exception:
                logger.exception("LLM guardrail check failed — allowing request")

        return decision

    async def _log_event(
        self,
        message: str,
        username: str,
        session_id: str | None,
        decision: GuardrailDecision,
        confidence: float | None,
    ) -> None:
        """Persist security event to DB asynchronously. Never blocks the response."""
        if self._engine is None:
            return
        asyncio.ensure_future(asyncio.shield(self._insert_event(
            message, username, session_id, decision, confidence
        )))

    async def _insert_event(
        self,
        message: str,
        username: str,
        session_id: str | None,
        decision: GuardrailDecision,
        confidence: float | None,
    ) -> None:
        try:
            async with self._engine.begin() as conn:
                await conn.execute(
                    text("""
                        INSERT INTO security_events
                            (username, session_id, message_hash, category, layer, confidence, blocked, flagged)
                        VALUES
                            (:username, :session_id, :message_hash, :category, :layer, :confidence, :blocked, :flagged)
                    """),
                    {
                        "username":     username,
                        "session_id":   session_id,
                        "message_hash": _sha256(message),
                        "category":     decision.category,
                        "layer":        decision.layer,
                        "confidence":   confidence if confidence is not None else 0.0,
                        "blocked":      not decision.allowed,
                        "flagged":      decision.flagged,
                    },
                )
        except Exception as exc:
            logger.warning("Failed to log security event: %s", exc)
