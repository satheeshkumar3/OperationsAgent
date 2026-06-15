"""KnowledgeIngestionService — chunks, embeds, and stores documents.

Production pipeline per file:
  1. Read/extract raw text (.txt or .pdf)
  2. Content-hash check — skip re-embedding if unchanged
  3. Orphan cleanup — delete old chunks before inserting new version
  4. Chunk + embed (batched, _BATCH_SIZE = 32)
  5. Extract section headings (heuristic, no LLM)
  6. Classify chunk types (LLM-batched, graceful fallback to "body")
  7. Generate document summary + metadata (LLM, graceful fallback to defaults)
  8. Upsert document metadata + summary
  9. Upsert chunks with full metadata
 10. Record ingestion version
"""
from __future__ import annotations

import hashlib
import logging
from pathlib import Path
from typing import TYPE_CHECKING

from app.rag.chunker import chunk_text
from app.rag.embedding.base import EmbeddingProvider
from app.rag.pdf_extractor import extract_text_from_pdf
from app.rag.vector_store.base import (
    DocumentMetadata,
    DocumentSummary,
    VectorChunk,
    VectorStore,
)

if TYPE_CHECKING:
    from app.rag.metadata_service import DocumentMetadataService

logger = logging.getLogger(__name__)

_BATCH_SIZE = 32


class KnowledgeIngestionService:
    """Scans a directory and populates the vector store with embedded chunks."""

    def __init__(
        self,
        knowledge_dir: Path,
        embedding_provider: EmbeddingProvider,
        vector_store: VectorStore,
        uploaded_by: str = "system",
        metadata_service: "DocumentMetadataService | None" = None,
    ) -> None:
        self._dir = knowledge_dir
        self._embedder = embedding_provider
        self._store = vector_store
        self._uploaded_by = uploaded_by
        self._metadata_svc = metadata_service

    async def ingest_all(self) -> int:
        """Ingest every ``.txt`` and ``.pdf`` file under ``knowledge_dir``.

        Each file is processed independently — a failure on one file is logged
        and skipped so the remaining files are still indexed.

        Returns:
            Number of new chunks embedded and stored across all files.
        """
        total_new = 0
        paths = sorted(
            list(self._dir.glob("*.txt")) + list(self._dir.glob("*.pdf"))
        )
        for path in paths:
            try:
                new = await self._ingest_file(path, self._uploaded_by)
                total_new += new
            except Exception:
                logger.exception(
                    "Failed to ingest '%s' — skipping file, others will continue.", path.name
                )
        logger.info("Knowledge ingestion complete — %d new chunk(s) indexed.", total_new)
        return total_new

    async def ingest_file(
        self, path: Path, uploaded_by: str = "", allowed_scopes: list[str] | None = None
    ) -> int:
        """Public wrapper — ingest a single file at runtime after upload.

        Args:
            path:        Absolute path to the file.
            uploaded_by: Username who triggered the upload (stored as metadata).

        Returns:
            Number of new chunks embedded and stored.
        """
        uploader = uploaded_by or self._uploaded_by
        new = await self._ingest_file(path, uploader, allowed_scopes=allowed_scopes or [])
        logger.info("Runtime ingestion complete — %d new chunk(s) from '%s'.", new, path.name)
        return new

    async def _ingest_file(
        self, path: Path, uploaded_by: str = "system", allowed_scopes: list[str] | None = None
    ) -> int:
        """Full ingestion pipeline for one file. Returns new-chunk count."""
        source = path.name

        # ── Step 1: Read / extract raw text ──────────────────────────────────
        if path.suffix.lower() == ".pdf":
            raw_text = extract_text_from_pdf(path).strip()
        else:
            raw_text = path.read_text(encoding="utf-8").strip()
        if not raw_text:
            return 0

        content_hash = _sha256(raw_text)

        # ── Step 2: Content-hash check ────────────────────────────────────────
        last_version = await self._store.get_last_version(source)
        if last_version and last_version.content_hash == content_hash:
            logger.debug(
                "Content unchanged for '%s' (hash=%s…) — recording re-ingest, no re-embedding.",
                source, content_hash[:12],
            )
            chunks_text = chunk_text(raw_text)
            await self._store.record_ingestion(
                source=source,
                chunk_count=len(chunks_text),
                content_hash=content_hash,
            )
            return 0

        # ── Step 3: Orphan cleanup ────────────────────────────────────────────
        deleted = await self._store.delete_by_source(source)
        if deleted:
            logger.info("Orphan cleanup: removed %d stale chunk(s) from '%s'.", deleted, source)

        # ── Step 4: Chunk + embed ─────────────────────────────────────────────
        chunks_text = chunk_text(raw_text)
        logger.info("Embedding %d chunk(s) from '%s'.", len(chunks_text), source)

        all_vectors: list[list[float]] = []
        for batch_start in range(0, len(chunks_text), _BATCH_SIZE):
            batch = chunks_text[batch_start: batch_start + _BATCH_SIZE]
            vectors = await self._embedder.embed(batch)
            all_vectors.extend(vectors)

        # ── Step 5: Section heading extraction (heuristic, no LLM) ───────────
        if self._metadata_svc is not None:
            section_headings = self._metadata_svc.extract_section_headings(chunks_text)
        else:
            section_headings = [""] * len(chunks_text)

        # ── Step 6: Chunk type classification (LLM, graceful fallback) ───────
        if self._metadata_svc is not None:
            chunk_types = await self._metadata_svc.classify_chunks(chunks_text)
        else:
            chunk_types = ["body"] * len(chunks_text)

        # ── Step 7: Generate document summary + metadata (LLM, graceful) ─────
        if self._metadata_svc is not None:
            summary_result = await self._metadata_svc.generate_document_summary(
                source, raw_text
            )
        else:
            # No metadata service — use filename as title, no summary
            summary_result = None

        # ── Step 8: Upsert document metadata ──────────────────────────────────
        doc_metadata = DocumentMetadata(
            source=source,
            title=summary_result.title if summary_result else _title_from_filename(source),
            category=summary_result.category if summary_result else "",
            tags=[],
            uploaded_by=uploaded_by,
        )
        await self._store.upsert_document_metadata(doc_metadata)

        # ── Step 8b: Upsert document summary (only if LLM generated one) ──────
        if summary_result and summary_result.full_summary:
            doc_summary = DocumentSummary(
                source=source,
                content_hash=content_hash,
                full_summary=summary_result.full_summary,
                key_topics=summary_result.key_topics,
                section_summaries=summary_result.section_summaries,
                model_used=summary_result.model_used,
            )
            await self._store.upsert_document_summary(doc_summary)
            logger.info(
                "Summary stored for '%s' (%d topics, %d sections).",
                source,
                len(summary_result.key_topics),
                len(summary_result.section_summaries),
            )

        # ── Step 9: Upsert chunks with full metadata ───────────────────────────
        for idx, (text, vector, heading, ctype) in enumerate(
            zip(chunks_text, all_vectors, section_headings, chunk_types)
        ):
            await self._store.upsert(
                VectorChunk(
                    source=source,
                    chunk_index=idx,
                    chunk_hash=_sha256(text),
                    text=text,
                    vector=vector,
                    uploaded_by=uploaded_by,
                    word_count=len(text.split()),
                    section_heading=heading,
                    chunk_type=ctype,
                    paragraph_index=idx,
                    allowed_scopes=list(allowed_scopes or []),
                )
            )

        # ── Step 10: Record ingestion version ─────────────────────────────────
        await self._store.record_ingestion(
            source=source,
            chunk_count=len(chunks_text),
            content_hash=content_hash,
        )

        return len(chunks_text)


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _title_from_filename(source: str) -> str:
    """Derive a readable title from a filename when no LLM is available."""
    stem = Path(source).stem
    return stem.replace("_", " ").replace("-", " ").title()
