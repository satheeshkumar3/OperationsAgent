"""DocumentMetadataService — extracts titles, generates LLM summaries,
and classifies chunk types during ingestion.

All LLM calls are optional — if llm_service is None or the LLM is unavailable,
every method returns safe defaults so ingestion never fails.
"""
from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from app.services.llm_service import LlmService

logger = logging.getLogger(__name__)

# Valid chunk types
CHUNK_TYPES = frozenset({
    "title", "definition", "procedure", "example",
    "requirement", "disclaimer", "body",
})

# Heuristic: a line is treated as a section heading if it is short, ends with
# a colon, or is written entirely in UPPER CASE.
_HEADING_RE = re.compile(
    r"^(?:[A-Z][A-Z\s\d\-\.]{2,79}|.{2,79}:)\s*$"
)


@dataclass
class DocumentSummaryResult:
    """Result returned by generate_document_summary()."""
    title: str = ""
    category: str = ""
    key_topics: list[str] = field(default_factory=list)
    full_summary: str = ""
    section_summaries: dict[str, str] = field(default_factory=dict)
    model_used: str = ""


_SUMMARY_PROMPT = """\
You are a document analyst for a banking operations AI assistant.
Read the following document and return ONLY valid JSON — no markdown, no explanation.

Required schema:
{
  "title": "<document title, 3-10 words>",
  "category": "<exactly one of: KYC|AML|disputes|fees|procedures|accounts|compliance|other>",
  "key_topics": ["<topic1>", "<topic2>", "<topic3>"],
  "full_summary": "<200-word factual summary of the document>",
  "section_summaries": {
    "<section name>": "<1-2 sentence factual summary>",
    ...
  }
}
"""

_CHUNK_CLASSIFY_PROMPT = """\
Classify each banking document chunk into exactly one type.

Types:
- title       : Document or section title line
- definition  : Defines a term or concept
- procedure   : Step-by-step instructions or process
- example     : Illustrative example or case study
- requirement : Regulatory or policy requirement / rule
- disclaimer  : Legal notice, caveat, or limitation
- body        : General narrative or background text

Respond ONLY with a JSON array of strings (one per chunk, same order).
Example: ["procedure", "definition", "body"]
"""


class DocumentMetadataService:
    """Extracts metadata and generates LLM summaries during ingestion.

    All public methods gracefully return defaults when the LLM is unavailable.
    """

    def __init__(self, llm_service: "LlmService | None" = None) -> None:
        self._llm = llm_service

    # ── Title extraction (no LLM) ────────────────────────────────────────────

    def extract_title(self, source: str, raw_text: str) -> str:
        """Extract a human-readable title from the document text or filename.

        Strategy:
        1. First non-empty line of the document if it is <120 chars
        2. Otherwise derive from filename: underscores/dashes → spaces, title case
        """
        for line in raw_text.splitlines():
            line = line.strip()
            if line and len(line) < 120:
                return line
        stem = Path(source).stem
        return stem.replace("_", " ").replace("-", " ").title()

    # ── Section heading extraction (no LLM) ──────────────────────────────────

    def extract_section_headings(self, chunks: list[str]) -> list[str]:
        """Assign a section heading to each chunk using heuristics.

        Scans chunks in order; when a chunk's first line looks like a heading,
        that becomes the current heading for all following chunks until the next
        heading is detected.

        Returns a list of heading strings (same length as *chunks*).
        """
        headings: list[str] = []
        current_heading = ""
        for chunk in chunks:
            first_line = chunk.splitlines()[0].strip() if chunk.strip() else ""
            if first_line and _HEADING_RE.match(first_line) and len(first_line) < 80:
                current_heading = first_line.rstrip(":")
            headings.append(current_heading)
        return headings

    # ── LLM summary generation ────────────────────────────────────────────────

    async def generate_document_summary(
        self,
        source: str,
        raw_text: str,
    ) -> DocumentSummaryResult:
        """Ask the LLM to summarise the document and extract metadata.

        Truncates very long documents to the first ~8 000 chars to stay within
        token limits while still capturing the most important content.
        Returns empty defaults on any LLM failure.
        """
        if self._llm is None or not self._llm.enabled:
            return DocumentSummaryResult(title=self.extract_title(source, raw_text))

        # Truncate to ~8 000 chars (~2 000 tokens) to stay within LLM context
        truncated = raw_text[:8_000]
        if len(raw_text) > 8_000:
            truncated += "\n\n[... document truncated for summary generation ...]"

        from app.models import ConversationTurn
        try:
            reply, _ = await self._llm.provider.generate(
                system_prompt=_SUMMARY_PROMPT,
                messages=[ConversationTurn(
                    role="user",
                    message=f"Document filename: {source}\n\n{truncated}",
                )],
                temperature=0.0,
                max_tokens=600,
            )
            clean = re.sub(r"```[a-z]*\n?|```", "", reply.strip())
            data = json.loads(clean)

            return DocumentSummaryResult(
                title=str(data.get("title", "") or self.extract_title(source, raw_text)),
                category=str(data.get("category", "") or "other").lower(),
                key_topics=[str(t) for t in data.get("key_topics", [])],
                full_summary=str(data.get("full_summary", "")),
                section_summaries={
                    str(k): str(v)
                    for k, v in (data.get("section_summaries") or {}).items()
                },
                model_used=self._llm.model_name or "",
            )
        except Exception as exc:
            logger.warning(
                "LLM summary generation failed for '%s' (%s) — using defaults.",
                source, exc,
            )
            return DocumentSummaryResult(title=self.extract_title(source, raw_text))

    # ── Chunk type classification ────────────────────────────────────────────

    async def classify_chunks(self, chunks: list[str]) -> list[str]:
        """Classify each chunk into one of the CHUNK_TYPES.

        Sends chunks in batches of 20 to keep prompt size manageable.
        Returns a list of chunk_type strings the same length as *chunks*.
        Falls back to "body" for all chunks on any failure.
        """
        if not chunks:
            return []

        if self._llm is None or not self._llm.enabled:
            return ["body"] * len(chunks)

        results: list[str] = []
        _BATCH = 20

        for batch_start in range(0, len(chunks), _BATCH):
            batch = chunks[batch_start: batch_start + _BATCH]
            classified = await self._classify_batch(batch)
            results.extend(classified)

        return results

    async def _classify_batch(self, batch: list[str]) -> list[str]:
        """Classify a single batch of chunks. Returns "body" for all on failure."""
        from app.models import ConversationTurn
        # Truncate each chunk to first 200 chars for the classification call
        truncated = [c[:200] for c in batch]
        try:
            reply, _ = await self._llm.provider.generate(  # type: ignore[union-attr]
                system_prompt=_CHUNK_CLASSIFY_PROMPT,
                messages=[ConversationTurn(
                    role="user",
                    message=json.dumps(truncated, ensure_ascii=False),
                )],
                temperature=0.0,
                max_tokens=100,
            )
            clean = re.sub(r"```[a-z]*\n?|```", "", reply.strip())
            parsed: list = json.loads(clean)
            # Validate and sanitize
            validated = [
                str(t).lower() if str(t).lower() in CHUNK_TYPES else "body"
                for t in parsed
            ]
            # Pad or truncate to match batch length
            if len(validated) < len(batch):
                validated += ["body"] * (len(batch) - len(validated))
            return validated[: len(batch)]
        except Exception as exc:
            logger.debug("Chunk classification failed for batch (%s) — defaulting to 'body'", exc)
            return ["body"] * len(batch)
