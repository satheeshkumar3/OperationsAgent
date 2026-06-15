from __future__ import annotations

import logging

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

from app.rag.vector_store.base import (
    DocumentMetadata,
    DocumentSummary,
    SearchResult,
    VectorChunk,
    VectorStore,
    VersionRecord,
)

logger = logging.getLogger(__name__)

_CREATE_EXTENSION = "CREATE EXTENSION IF NOT EXISTS vector;"

# chunk_tsv is a generated column — always in sync with chunk_text, no manual updates needed.
_CREATE_TABLE = """
CREATE TABLE IF NOT EXISTS knowledge_chunks (
    id             BIGSERIAL PRIMARY KEY,
    source         TEXT NOT NULL,
    chunk_index    INT  NOT NULL,
    chunk_hash     TEXT NOT NULL,
    chunk_text     TEXT NOT NULL,
    embedding      vector({dims}),
    chunk_tsv      tsvector GENERATED ALWAYS AS (to_tsvector('english', chunk_text)) STORED,
    allowed_scopes TEXT[] NOT NULL DEFAULT '{{}}',
    created_at     TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (source, chunk_index)
);
"""

# Migration: add allowed_scopes to existing tables
_ADD_ALLOWED_SCOPES_COLUMN = """
ALTER TABLE knowledge_chunks
    ADD COLUMN IF NOT EXISTS allowed_scopes TEXT[] NOT NULL DEFAULT '{}';
CREATE INDEX IF NOT EXISTS knowledge_chunks_allowed_scopes_idx
    ON knowledge_chunks USING gin(allowed_scopes);
"""

# Migration: add the generated tsvector column to tables created before this change.
_ADD_TSV_COLUMN = """
ALTER TABLE knowledge_chunks
    ADD COLUMN IF NOT EXISTS chunk_tsv
        tsvector GENERATED ALWAYS AS (to_tsvector('english', chunk_text)) STORED;
"""

# Migration: add richer chunk metadata columns (idempotent — IF NOT EXISTS).
_ADD_CHUNK_METADATA_COLUMNS = """
ALTER TABLE knowledge_chunks ADD COLUMN IF NOT EXISTS uploaded_by      TEXT DEFAULT '';
ALTER TABLE knowledge_chunks ADD COLUMN IF NOT EXISTS word_count       INT  DEFAULT 0;
ALTER TABLE knowledge_chunks ADD COLUMN IF NOT EXISTS page_number      INT;
ALTER TABLE knowledge_chunks ADD COLUMN IF NOT EXISTS section_heading  TEXT DEFAULT '';
ALTER TABLE knowledge_chunks ADD COLUMN IF NOT EXISTS chunk_type       TEXT DEFAULT 'body';
ALTER TABLE knowledge_chunks ADD COLUMN IF NOT EXISTS paragraph_index  INT  DEFAULT 0;
"""

# ── Document metadata table ──────────────────────────────────────────────────
_CREATE_DOCUMENT_METADATA_TABLE = """
CREATE TABLE IF NOT EXISTS knowledge_document_metadata (
    id             BIGSERIAL PRIMARY KEY,
    source         TEXT NOT NULL UNIQUE,
    title          TEXT NOT NULL DEFAULT '',
    description    TEXT NOT NULL DEFAULT '',
    category       TEXT NOT NULL DEFAULT '',
    tags           TEXT[] NOT NULL DEFAULT '{}',
    effective_date DATE,
    expiry_date    DATE,
    language       TEXT NOT NULL DEFAULT 'en',
    confidence     TEXT NOT NULL DEFAULT 'high',
    source_url     TEXT NOT NULL DEFAULT '',
    uploaded_by    TEXT NOT NULL DEFAULT '',
    uploaded_at    TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at     TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
"""

_CREATE_DOCUMENT_METADATA_IDX = """
CREATE INDEX IF NOT EXISTS knowledge_document_metadata_category_idx
    ON knowledge_document_metadata (category);
"""

_UPSERT_DOCUMENT_METADATA = """
INSERT INTO knowledge_document_metadata
    (source, title, description, category, tags, effective_date, expiry_date,
     language, confidence, source_url, uploaded_by, updated_at)
VALUES
    (:source, :title, :description, :category, :tags, :effective_date, :expiry_date,
     :language, :confidence, :source_url, :uploaded_by, NOW())
ON CONFLICT (source) DO UPDATE SET
    title          = EXCLUDED.title,
    description    = EXCLUDED.description,
    category       = EXCLUDED.category,
    tags           = EXCLUDED.tags,
    effective_date = EXCLUDED.effective_date,
    expiry_date    = EXCLUDED.expiry_date,
    language       = EXCLUDED.language,
    confidence     = EXCLUDED.confidence,
    source_url     = EXCLUDED.source_url,
    uploaded_by    = EXCLUDED.uploaded_by,
    updated_at     = NOW();
"""

_GET_DOCUMENT_METADATA = """
SELECT source, title, description, category, tags, effective_date, expiry_date,
       language, confidence, source_url, uploaded_by
FROM   knowledge_document_metadata
WHERE  source = :source;
"""

_LIST_DOCUMENT_METADATA = """
SELECT source, title, description, category, tags, effective_date, expiry_date,
       language, confidence, source_url, uploaded_by
FROM   knowledge_document_metadata
ORDER  BY source;
"""

# ── Document summaries table ──────────────────────────────────────────────────
_CREATE_DOCUMENT_SUMMARIES_TABLE = """
CREATE TABLE IF NOT EXISTS knowledge_document_summaries (
    id                BIGSERIAL PRIMARY KEY,
    source            TEXT NOT NULL,
    content_hash      TEXT NOT NULL,
    full_summary      TEXT NOT NULL DEFAULT '',
    key_topics        TEXT[] NOT NULL DEFAULT '{}',
    section_summaries JSONB NOT NULL DEFAULT '{}',
    generated_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    model_used        TEXT NOT NULL DEFAULT '',
    UNIQUE (source, content_hash)
);
"""

_CREATE_DOCUMENT_SUMMARIES_IDX = """
CREATE INDEX IF NOT EXISTS knowledge_document_summaries_source_idx
    ON knowledge_document_summaries (source);
"""

_UPSERT_DOCUMENT_SUMMARY = """
INSERT INTO knowledge_document_summaries
    (source, content_hash, full_summary, key_topics, section_summaries, model_used)
VALUES
    (:source, :content_hash, :full_summary, :key_topics, :section_summaries, :model_used)
ON CONFLICT (source, content_hash) DO UPDATE SET
    full_summary      = EXCLUDED.full_summary,
    key_topics        = EXCLUDED.key_topics,
    section_summaries = EXCLUDED.section_summaries,
    model_used        = EXCLUDED.model_used,
    generated_at      = NOW();
"""

_GET_DOCUMENT_SUMMARY = """
SELECT source, content_hash, full_summary, key_topics, section_summaries, model_used
FROM   knowledge_document_summaries
WHERE  source = :source
ORDER  BY generated_at DESC
LIMIT  1;
"""

_CREATE_HASH_INDEX = """
CREATE INDEX IF NOT EXISTS knowledge_chunks_hash_idx
    ON knowledge_chunks (chunk_hash);
"""

# HNSW replaces IVFFlat: supports incremental inserts without full rebuilds,
# and gives better recall on small-to-medium datasets.
_DROP_IVFFLAT_INDEX = "DROP INDEX IF EXISTS knowledge_chunks_embedding_idx;"

_CREATE_HNSW_INDEX = """
CREATE INDEX IF NOT EXISTS knowledge_chunks_embedding_hnsw_idx
    ON knowledge_chunks
    USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64);
"""

_CREATE_GIN_INDEX = """
CREATE INDEX IF NOT EXISTS knowledge_chunks_tsv_gin_idx
    ON knowledge_chunks USING gin(chunk_tsv);
"""

_UPSERT = """
INSERT INTO knowledge_chunks (source, chunk_index, chunk_hash, chunk_text, embedding,
                               uploaded_by, word_count, page_number,
                               section_heading, chunk_type, paragraph_index, allowed_scopes)
VALUES (:source, :chunk_index, :chunk_hash, :chunk_text, :embedding,
        :uploaded_by, :word_count, :page_number,
        :section_heading, :chunk_type, :paragraph_index, :allowed_scopes)
ON CONFLICT (source, chunk_index)
DO UPDATE SET
    chunk_hash       = EXCLUDED.chunk_hash,
    chunk_text       = EXCLUDED.chunk_text,
    embedding        = EXCLUDED.embedding,
    uploaded_by      = EXCLUDED.uploaded_by,
    word_count       = EXCLUDED.word_count,
    page_number      = EXCLUDED.page_number,
    section_heading  = EXCLUDED.section_heading,
    chunk_type       = EXCLUDED.chunk_type,
    paragraph_index  = EXCLUDED.paragraph_index,
    allowed_scopes   = EXCLUDED.allowed_scopes,
    created_at       = NOW();
"""

_GET_LAST_VERSION = """
SELECT source, content_hash, chunk_count
FROM   knowledge_document_versions
WHERE  source = :source
ORDER  BY ingested_at DESC
LIMIT  1;
"""

# Pure cosine-similarity search with ACL filter.
# allowed_scopes = '{}' means public (no restriction).
# ACL + expiry filter subquery — reused in both search paths.
# Excludes chunks whose document has expired (expiry_date <= NOW()).
# allowed_scopes = '{}' means public; non-empty requires overlap with user scopes.
_ACTIVE_CHUNKS_FILTER = """
    LEFT JOIN knowledge_document_metadata m ON m.source = knowledge_chunks.source
    WHERE (allowed_scopes = '{}' OR allowed_scopes && CAST(:user_scopes AS TEXT[]))
      AND (m.expiry_date IS NULL OR m.expiry_date > NOW())
"""

_VECTOR_SEARCH = """
SELECT kc.source, kc.chunk_index, kc.chunk_text,
       1 - (kc.embedding <=> CAST(:query_vec AS vector)) AS score
FROM   knowledge_chunks kc
       LEFT JOIN knowledge_document_metadata m ON m.source = kc.source
WHERE  (kc.allowed_scopes = '{}' OR kc.allowed_scopes && CAST(:user_scopes AS TEXT[]))
  AND  (m.expiry_date IS NULL OR m.expiry_date > NOW())
ORDER  BY kc.embedding <=> CAST(:query_vec AS vector)
LIMIT  :limit;
"""

_HYBRID_SEARCH = """
WITH
vector_ranked AS (
    SELECT kc.source, kc.chunk_index, kc.chunk_text,
           ROW_NUMBER() OVER (ORDER BY kc.embedding <=> CAST(:query_vec AS vector)) AS rank
    FROM   knowledge_chunks kc
           LEFT JOIN knowledge_document_metadata m ON m.source = kc.source
    WHERE  (kc.allowed_scopes = '{}' OR kc.allowed_scopes && CAST(:user_scopes AS TEXT[]))
      AND  (m.expiry_date IS NULL OR m.expiry_date > NOW())
    LIMIT  :candidates
),
text_ranked AS (
    SELECT kc.source, kc.chunk_index, kc.chunk_text,
           ROW_NUMBER() OVER (
               ORDER BY ts_rank_cd(kc.chunk_tsv, plainto_tsquery('english', :query_text)) DESC
           ) AS rank
    FROM   knowledge_chunks kc
           LEFT JOIN knowledge_document_metadata m ON m.source = kc.source
    WHERE  (kc.allowed_scopes = '{}' OR kc.allowed_scopes && CAST(:user_scopes AS TEXT[]))
      AND  (m.expiry_date IS NULL OR m.expiry_date > NOW())
      AND  kc.chunk_tsv @@ plainto_tsquery('english', :query_text)
    LIMIT  :candidates
),
rrf AS (
    SELECT
        COALESCE(v.source,      t.source)      AS source,
        COALESCE(v.chunk_index, t.chunk_index) AS chunk_index,
        COALESCE(v.chunk_text,  t.chunk_text)  AS chunk_text,
        COALESCE(1.0 / (60.0 + v.rank), 0.0) +
        COALESCE(1.0 / (60.0 + t.rank), 0.0)  AS rrf_score
    FROM        vector_ranked v
    FULL OUTER JOIN text_ranked t
        ON v.source = t.source AND v.chunk_index = t.chunk_index
)
SELECT source, chunk_index, chunk_text, rrf_score AS score
FROM   rrf
ORDER  BY rrf_score DESC
LIMIT  :limit;
"""

# BM25-only fallback — used when vector search fails (embedding service down, index error).
# No embedding needed — pure full-text search with ACL + expiry filter.
_BM25_ONLY_SEARCH = """
SELECT kc.source, kc.chunk_index, kc.chunk_text,
       ts_rank_cd(kc.chunk_tsv, plainto_tsquery('english', :query_text)) AS score
FROM   knowledge_chunks kc
       LEFT JOIN knowledge_document_metadata m ON m.source = kc.source
WHERE  kc.chunk_tsv @@ plainto_tsquery('english', :query_text)
  AND  (kc.allowed_scopes = '{}' OR kc.allowed_scopes && CAST(:user_scopes AS TEXT[]))
  AND  (m.expiry_date IS NULL OR m.expiry_date > NOW())
ORDER  BY score DESC
LIMIT  :limit;
"""

_HAS_CHUNK     = "SELECT 1 FROM knowledge_chunks WHERE chunk_hash = :hash LIMIT 1;"
_DELETE_SOURCE = "DELETE FROM knowledge_chunks WHERE source = :source;"
_COUNT_ALL     = "SELECT COUNT(*) FROM knowledge_chunks;"

# Document version log — one row per ingestion event, never mutated.
_CREATE_VERSION_TABLE = """
CREATE TABLE IF NOT EXISTS knowledge_document_versions (
    id           BIGSERIAL PRIMARY KEY,
    source       TEXT        NOT NULL,
    ingested_at  TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    chunk_count  INT         NOT NULL,
    content_hash TEXT        NOT NULL
);
"""

_CREATE_VERSION_INDEX = """
CREATE INDEX IF NOT EXISTS knowledge_document_versions_source_idx
    ON knowledge_document_versions (source, ingested_at DESC);
"""

_INSERT_VERSION = """
INSERT INTO knowledge_document_versions (source, chunk_count, content_hash)
VALUES (:source, :chunk_count, :content_hash);
"""


class PgVectorStore(VectorStore):
    """Postgres-backed vector store using pgvector (HNSW) + full-text hybrid search."""

    def __init__(self, engine: AsyncEngine, dimensions: int) -> None:
        self._engine = engine
        self._dimensions = dimensions

    @property
    def supports_hybrid(self) -> bool:
        return True

    async def initialize(self) -> None:
        """Create the pgvector extension, table, indexes, and all supporting tables."""
        async with self._engine.begin() as conn:
            await conn.execute(text(_CREATE_EXTENSION))
            await conn.execute(text(_CREATE_TABLE.format(dims=self._dimensions)))
            # Idempotent column migrations — safe to run on every startup
            await conn.execute(text(_ADD_TSV_COLUMN))
            for stmt in _ADD_CHUNK_METADATA_COLUMNS.strip().split(";"):
                stmt = stmt.strip()
                if stmt:
                    await conn.execute(text(stmt))
            await conn.execute(text(_CREATE_HASH_INDEX))
            await conn.execute(text(_CREATE_GIN_INDEX))
            # Drop legacy IVFFlat index before creating HNSW.
            await conn.execute(text(_DROP_IVFFLAT_INDEX))
            await conn.execute(text(_CREATE_HNSW_INDEX))
            # Version log — append-only, one row per ingestion event.
            await conn.execute(text(_CREATE_VERSION_TABLE))
            await conn.execute(text(_CREATE_VERSION_INDEX))
            # Document-level metadata and summaries tables
            await conn.execute(text(_CREATE_DOCUMENT_METADATA_TABLE))
            await conn.execute(text(_CREATE_DOCUMENT_METADATA_IDX))
            await conn.execute(text(_CREATE_DOCUMENT_SUMMARIES_TABLE))
            await conn.execute(text(_CREATE_DOCUMENT_SUMMARIES_IDX))
            # ACL migration — adds allowed_scopes if not present
            for stmt in _ADD_ALLOWED_SCOPES_COLUMN.strip().split(";"):
                stmt = stmt.strip()
                if stmt:
                    await conn.execute(text(stmt))
        logger.info("PgVectorStore initialised (HNSW + hybrid search + ACL + metadata ready).")

    async def get_last_version(self, source: str) -> VersionRecord | None:
        """Return the most recent ingestion record for *source*, or None."""
        async with self._engine.connect() as conn:
            result = await conn.execute(text(_GET_LAST_VERSION), {"source": source})
            row = result.fetchone()
        if row is None:
            return None
        return VersionRecord(
            source=row.source,
            content_hash=row.content_hash,
            chunk_count=row.chunk_count,
        )

    async def upsert(self, chunk: VectorChunk) -> None:
        vec_literal = "[" + ",".join(str(v) for v in chunk.vector) + "]"
        async with self._engine.begin() as conn:
            await conn.execute(
                text(_UPSERT),
                {
                    "source":          chunk.source,
                    "chunk_index":     chunk.chunk_index,
                    "chunk_hash":      chunk.chunk_hash,
                    "chunk_text":      chunk.text,
                    "embedding":       vec_literal,
                    "uploaded_by":     chunk.uploaded_by,
                    "word_count":      chunk.word_count,
                    "page_number":     chunk.page_number,
                    "section_heading": chunk.section_heading,
                    "chunk_type":      chunk.chunk_type,
                    "paragraph_index": chunk.paragraph_index,
                    "allowed_scopes":  chunk.allowed_scopes or [],
                },
            )

    # ── Document metadata ────────────────────────────────────────────────────

    async def upsert_document_metadata(self, metadata: DocumentMetadata) -> None:
        """Insert or update document-level metadata."""
        import json as _json
        async with self._engine.begin() as conn:
            await conn.execute(
                text(_UPSERT_DOCUMENT_METADATA),
                {
                    "source":         metadata.source,
                    "title":          metadata.title,
                    "description":    metadata.description,
                    "category":       metadata.category,
                    "tags":           metadata.tags,
                    "effective_date": metadata.effective_date,
                    "expiry_date":    metadata.expiry_date,
                    "language":       metadata.language,
                    "confidence":     metadata.confidence,
                    "source_url":     metadata.source_url,
                    "uploaded_by":    metadata.uploaded_by,
                },
            )

    async def get_document_metadata(self, source: str) -> DocumentMetadata | None:
        """Return document metadata for *source*, or None."""
        async with self._engine.connect() as conn:
            result = await conn.execute(text(_GET_DOCUMENT_METADATA), {"source": source})
            row = result.fetchone()
        if row is None:
            return None
        return DocumentMetadata(
            source=row.source,
            title=row.title or "",
            description=row.description or "",
            category=row.category or "",
            tags=list(row.tags or []),
            effective_date=str(row.effective_date) if row.effective_date else None,
            expiry_date=str(row.expiry_date) if row.expiry_date else None,
            language=row.language or "en",
            confidence=row.confidence or "high",
            source_url=row.source_url or "",
            uploaded_by=row.uploaded_by or "",
        )

    async def list_document_metadata(self) -> list[DocumentMetadata]:
        """Return metadata for all known documents."""
        async with self._engine.connect() as conn:
            result = await conn.execute(text(_LIST_DOCUMENT_METADATA))
            rows = result.fetchall()
        return [
            DocumentMetadata(
                source=row.source,
                title=row.title or "",
                description=row.description or "",
                category=row.category or "",
                tags=list(row.tags or []),
                effective_date=str(row.effective_date) if row.effective_date else None,
                expiry_date=str(row.expiry_date) if row.expiry_date else None,
                language=row.language or "en",
                confidence=row.confidence or "high",
                source_url=row.source_url or "",
                uploaded_by=row.uploaded_by or "",
            )
            for row in rows
        ]

    # ── Document summaries ────────────────────────────────────────────────────

    async def upsert_document_summary(self, summary: DocumentSummary) -> None:
        """Insert or update an LLM-generated document summary."""
        import json as _json
        async with self._engine.begin() as conn:
            await conn.execute(
                text(_UPSERT_DOCUMENT_SUMMARY),
                {
                    "source":            summary.source,
                    "content_hash":      summary.content_hash,
                    "full_summary":      summary.full_summary,
                    "key_topics":        summary.key_topics,
                    "section_summaries": _json.dumps(summary.section_summaries),
                    "model_used":        summary.model_used,
                },
            )

    async def get_document_summary(self, source: str) -> DocumentSummary | None:
        """Return the latest LLM summary for *source*, or None."""
        import json as _json
        async with self._engine.connect() as conn:
            result = await conn.execute(text(_GET_DOCUMENT_SUMMARY), {"source": source})
            row = result.fetchone()
        if row is None:
            return None
        section_summaries = row.section_summaries
        if isinstance(section_summaries, str):
            section_summaries = _json.loads(section_summaries)
        return DocumentSummary(
            source=row.source,
            content_hash=row.content_hash,
            full_summary=row.full_summary or "",
            key_topics=list(row.key_topics or []),
            section_summaries=dict(section_summaries or {}),
            model_used=row.model_used or "",
        )

    async def search(
        self,
        query_vector: list[float],
        limit: int = 4,
        user_scopes: list[str] | None = None,
    ) -> list[SearchResult]:
        vec_literal = "[" + ",".join(str(v) for v in query_vector) + "]"
        async with self._engine.connect() as conn:
            result = await conn.execute(
                text(_VECTOR_SEARCH),
                {"query_vec": vec_literal, "limit": limit,
                 "user_scopes": list(user_scopes or [])},
            )
            rows = result.fetchall()
        return [
            SearchResult(
                source=row.source,
                chunk_index=row.chunk_index,
                text=row.chunk_text,
                score=float(row.score),
            )
            for row in rows
        ]

    async def hybrid_search(
        self,
        query_vector: list[float],
        query_text: str,
        limit: int = 4,
        user_scopes: list[str] | None = None,
    ) -> list[SearchResult]:
        """RRF-fused vector + BM25 search with ACL filter. Falls back to vector-only on error."""
        vec_literal = "[" + ",".join(str(v) for v in query_vector) + "]"
        candidates  = max(limit * 3, 20)
        scopes      = list(user_scopes or [])
        try:
            async with self._engine.connect() as conn:
                result = await conn.execute(
                    text(_HYBRID_SEARCH),
                    {
                        "query_vec":   vec_literal,
                        "query_text":  query_text,
                        "candidates":  candidates,
                        "limit":       limit,
                        "user_scopes": scopes,
                    },
                )
                rows = result.fetchall()
        except Exception:
            logger.warning("Hybrid search failed — falling back to BM25-only.", exc_info=True)
            return await self.bm25_search(query_text=query_text, limit=limit, user_scopes=scopes)

        return [
            SearchResult(
                source=row.source,
                chunk_index=row.chunk_index,
                text=row.chunk_text,
                score=float(row.score),
            )
            for row in rows
        ]

    async def bm25_search(
        self,
        query_text: str,
        limit: int = 4,
        user_scopes: list[str] | None = None,
    ) -> list[SearchResult]:
        """Pure BM25 full-text search — no embedding required.

        Used as a last-resort fallback when the vector index is unavailable.
        Applies ACL + expiry filters same as hybrid search.
        Returns empty list (not an error) if no rows match.
        """
        scopes = list(user_scopes or [])
        try:
            async with self._engine.connect() as conn:
                result = await conn.execute(
                    text(_BM25_ONLY_SEARCH),
                    {"query_text": query_text, "limit": limit, "user_scopes": scopes},
                )
                rows = result.fetchall()
            return [
                SearchResult(
                    source=row.source,
                    chunk_index=row.chunk_index,
                    text=row.chunk_text,
                    score=float(row.score),
                )
                for row in rows
            ]
        except Exception:
            logger.warning("BM25 search also failed — returning empty results.", exc_info=True)
            return []

    async def has_chunk(self, chunk_hash: str) -> bool:
        async with self._engine.connect() as conn:
            result = await conn.execute(text(_HAS_CHUNK), {"hash": chunk_hash})
            return result.fetchone() is not None

    async def delete_by_source(self, source: str) -> int:
        async with self._engine.begin() as conn:
            result = await conn.execute(text(_DELETE_SOURCE), {"source": source})
            deleted = result.rowcount
        if deleted:
            logger.info("Deleted %d chunk(s) for source '%s'.", deleted, source)
        return deleted

    async def record_ingestion(
        self,
        source: str,
        chunk_count: int,
        content_hash: str,
    ) -> None:
        """Append one row to the document version log."""
        async with self._engine.begin() as conn:
            await conn.execute(
                text(_INSERT_VERSION),
                {"source": source, "chunk_count": chunk_count, "content_hash": content_hash},
            )
        logger.debug(
            "Version recorded: source=%s chunks=%d hash=%s…",
            source, chunk_count, content_hash[:12],
        )

    async def ensure_vector_index(self) -> None:
        # HNSW maintains itself on insert/delete — no manual rebuild needed.
        pass
