from __future__ import annotations

import re
from functools import lru_cache

# Token limits for common embedding models:
#   text-embedding-3-small / text-embedding-3-large : 8 191 tokens
#   all-MiniLM-L6-v2 (sentence-transformers)        : 256 tokens
# The defaults below are conservative enough for both.
_DEFAULT_MAX_TOKENS  = 200   # hard upper bound per chunk
_DEFAULT_MIN_TOKENS  = 20    # merge fragments shorter than this
_DEFAULT_OVERLAP_TOKENS = 20 # tokens carried from the previous chunk


@lru_cache(maxsize=1)
def _get_tokenizer():
    """Return a tiktoken encoder, falling back to a character proxy if unavailable."""
    try:
        import tiktoken
        return tiktoken.get_encoding("cl100k_base")
    except Exception:
        return None


def _count_tokens(text: str) -> int:
    enc = _get_tokenizer()
    if enc is None:
        return len(text) // 4  # ~4 chars per token as a rough fallback
    return len(enc.encode(text))


def chunk_text(
    text: str,
    max_tokens: int = _DEFAULT_MAX_TOKENS,
    min_tokens: int = _DEFAULT_MIN_TOKENS,
    overlap_tokens: int = _DEFAULT_OVERLAP_TOKENS,
) -> list[str]:
    """Split *text* into overlapping, token-bounded chunks.

    Args:
        text:           Raw document text.
        max_tokens:     Target upper bound for chunk length (tokens).
        min_tokens:     Minimum useful chunk length; shorter fragments are merged up.
        overlap_tokens: Tokens carried from the tail of each chunk into the next.

    Returns:
        Ordered list of non-empty chunk strings with overlap applied.
    """
    raw_paragraphs = re.split(r"\n{2,}", text.strip())

    sentences: list[str] = []
    for para in raw_paragraphs:
        para = para.strip()
        if not para:
            continue
        if _count_tokens(para) <= max_tokens:
            sentences.append(para)
        else:
            sentences.extend(_split_sentences(para, max_tokens))

    base_chunks: list[str] = []
    buffer = ""
    buffer_tokens = 0
    for sent in sentences:
        sent = sent.strip()
        if not sent:
            continue
        sent_tokens = _count_tokens(sent)
        if buffer and buffer_tokens + 1 + sent_tokens > max_tokens:
            base_chunks.append(buffer)
            buffer = sent
            buffer_tokens = sent_tokens
        else:
            buffer = (buffer + " " + sent).strip() if buffer else sent
            buffer_tokens = _count_tokens(buffer)
    if buffer:
        base_chunks.append(buffer)

    if overlap_tokens <= 0 or len(base_chunks) <= 1:
        return [c for c in base_chunks if c]

    enc = _get_tokenizer()
    overlapped: list[str] = [base_chunks[0]]
    for i in range(1, len(base_chunks)):
        prev = base_chunks[i - 1]
        if enc is not None:
            prev_tok = enc.encode(prev)
            tail_tokens = prev_tok[-overlap_tokens:]
            tail = enc.decode(tail_tokens)
        else:
            # char fallback: approximate overlap_tokens * 4 chars
            tail = prev[-(overlap_tokens * 4):]
        combined = (tail + " " + base_chunks[i]).strip()
        overlapped.append(combined)

    return [c for c in overlapped if c]


def _split_sentences(text: str, max_tokens: int) -> list[str]:
    """Naively split *text* on sentence-ending punctuation."""
    parts = re.split(r"(?<=[.?!])\s+", text)
    result: list[str] = []
    buffer = ""
    buffer_tokens = 0
    for part in parts:
        part_tokens = _count_tokens(part)
        if buffer and buffer_tokens + 1 + part_tokens > max_tokens:
            result.append(buffer)
            buffer = part
            buffer_tokens = part_tokens
        else:
            buffer = (buffer + " " + part).strip() if buffer else part
            buffer_tokens = _count_tokens(buffer)
    if buffer:
        result.append(buffer)
    return result
