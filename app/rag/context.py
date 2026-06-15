from __future__ import annotations

from app.rag.retriever import KnowledgeChunk

# ~3 000 tokens for typical English prose — safely within any hosted model's context window.
MAX_CONTEXT_CHARS = 12_000

# Budget reserved for summaries when present — ensures chunks still fit.
_SUMMARY_MAX_CHARS = 3_000


def build_context(
    matches: list[KnowledgeChunk],
    summaries: dict[str, str] | None = None,
) -> tuple[str, list[str]]:
    """Build the LLM context string and document list from retrieved chunks.

    Args:
        matches:   Ranked list of retrieved chunks (best first).
        summaries: Optional mapping of source filename → full_summary string.
                   When provided, a summary block is prepended for each unique
                   source so the LLM has high-level document framing before
                   reading specific chunks.

    Returns:
        context:   Source-labelled chunks (and optional summary blocks) joined
                   by blank lines, capped at MAX_CONTEXT_CHARS.
        documents: Ordered, deduplicated list of source filenames.
    """
    documents = list(dict.fromkeys(m.source for m in matches))
    parts: list[str] = []
    budget = MAX_CONTEXT_CHARS

    # ── Prepend summary blocks (one per unique source, highest-ranked first) ──
    if summaries:
        summary_budget = min(_SUMMARY_MAX_CHARS, budget // 2)
        for source in documents:
            if source not in summaries:
                continue
            summary_text = summaries[source].strip()
            if not summary_text:
                continue
            entry = f"[DOCUMENT SUMMARY: {source}]\n{summary_text}"
            if len(entry) > summary_budget:
                # Truncate the summary rather than skipping it entirely
                entry = entry[: summary_budget - 3] + "..."
            parts.append(entry)
            budget -= len(entry)
            summary_budget -= len(entry)
            if summary_budget <= 0:
                break

    # ── Append retrieved chunks ───────────────────────────────────────────────
    for m in matches:
        entry = f"[{m.source}]\n{m.text}"
        if len(entry) > budget:
            break
        parts.append(entry)
        budget -= len(entry)

    return "\n\n".join(parts), documents
