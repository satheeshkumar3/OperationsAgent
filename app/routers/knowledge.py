from __future__ import annotations

import asyncio
import logging
import re
from datetime import datetime, timezone
from pathlib import Path

from fastapi import APIRouter, Depends, Form, HTTPException, Request, UploadFile, status
from pydantic import BaseModel

from app.models import UserRecord
from app.rag.ingestion import KnowledgeIngestionService
from app.rag.vector_store.base import DocumentMetadata
from app.rag.vector_store.pg_vector import PgVectorStore
from app.security.dependencies import require_scopes
from app.security.scopes import ADMIN

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1/knowledge", tags=["knowledge"])

_SAFE_FILENAME = re.compile(r"^[\w\-]+\.(txt|pdf)$", re.ASCII)

_ALLOWED_CONTENT_TYPES = {
    "text/plain",
    "application/pdf",
    "application/octet-stream",  # some browsers send this for both txt and pdf
}

# PII patterns for pre-ingestion scanning.
# Matches US SSNs (123-45-6789) and 16-digit card numbers (with optional spaces/dashes).
_PII_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("SSN",         re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    ("credit card", re.compile(r"\b(?:\d{4}[-\s]?){3}\d{4}\b")),
]


def _scan_for_pii(text: str) -> list[str]:
    """Return a list of PII type names found in *text*, empty if clean."""
    return [label for label, pattern in _PII_PATTERNS if pattern.search(text)]


class DocumentInfo(BaseModel):
    filename: str
    size_bytes: int
    modified_at: str          # ISO-8601
    # Metadata from knowledge_document_metadata table
    title: str = ""
    category: str = ""
    tags: list[str] = []
    confidence: str = "high"
    effective_date: str | None = None
    # Summary from knowledge_document_summaries table
    summary: str = ""
    key_topics: list[str] = []
    chunks_indexed: int = 0


class UploadAccepted(BaseModel):
    filename: str
    status: str = "indexing"   # always "indexing" — background task started


class UploadResult(BaseModel):
    filename: str
    chunks_indexed: int


class DocumentStatus(BaseModel):
    filename: str
    status: str          # "indexing" | "ready" | "not_found"
    chunks_indexed: int


class DeleteResult(BaseModel):
    filename: str
    deleted: bool
    chunks_removed: int


@router.get("/documents", response_model=list[DocumentInfo])
async def list_documents(
    request: Request,
    _user: UserRecord = Depends(require_scopes(ADMIN)),
) -> list[DocumentInfo]:
    """Return metadata for every .txt and .pdf file in the knowledge directory,
    enriched with titles, categories, summaries, and chunk counts from the DB.
    """
    knowledge_dir: Path = request.app.state.knowledge_dir
    vector_store: PgVectorStore = request.app.state.vector_store

    paths = sorted(
        list(knowledge_dir.glob("*.txt")) + list(knowledge_dir.glob("*.pdf"))
    )

    # Fetch all metadata + summaries in bulk (one query each)
    try:
        all_metadata = {m.source: m for m in await vector_store.list_document_metadata()}
    except Exception:
        all_metadata = {}

    docs: list[DocumentInfo] = []
    for path in paths:
        stat = path.stat()
        meta = all_metadata.get(path.name)

        summary_text = ""
        key_topics: list[str] = []
        try:
            doc_summary = await vector_store.get_document_summary(path.name)
            if doc_summary:
                summary_text = doc_summary.full_summary
                key_topics = doc_summary.key_topics
        except Exception:
            pass

        version = None
        try:
            version = await vector_store.get_last_version(path.name)
        except Exception:
            pass

        docs.append(DocumentInfo(
            filename=path.name,
            size_bytes=stat.st_size,
            modified_at=datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).isoformat(),
            title=meta.title if meta else "",
            category=meta.category if meta else "",
            tags=meta.tags if meta else [],
            confidence=meta.confidence if meta else "high",
            effective_date=meta.effective_date if meta else None,
            summary=summary_text,
            key_topics=key_topics,
            chunks_indexed=version.chunk_count if version else 0,
        ))
    return docs


@router.post("/upload", response_model=UploadAccepted, status_code=status.HTTP_202_ACCEPTED)
async def upload_document(
    request: Request,
    file: UploadFile,
    user: UserRecord = Depends(require_scopes(ADMIN)),
    # Optional metadata fields (all have defaults)
    title: str = Form(default=""),
    description: str = Form(default=""),
    category: str = Form(default=""),
    tags: str = Form(default=""),              # comma-separated
    effective_date: str = Form(default=""),    # ISO date: YYYY-MM-DD
    confidence: str = Form(default="high"),    # high|medium|draft
    source_url: str = Form(default=""),
    allowed_scopes: str = Form(default=""),    # comma-separated scopes; empty = public
) -> UploadAccepted:
    """Upload a .txt or .pdf file and index it asynchronously.
    Optionally supply document metadata via form fields.

    The file is validated and saved synchronously (fast), then embedding and
    indexing run in the background. Poll ``GET /documents/{filename}/status``
    to check when indexing is complete.
    """
    filename = file.filename or ""
    if not _SAFE_FILENAME.match(filename):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=(
                "Invalid filename. Only .txt or .pdf files with alphanumeric, "
                "hyphen, or underscore characters are accepted."
            ),
        )

    if file.content_type and file.content_type not in _ALLOWED_CONTENT_TYPES:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Only plain text (.txt) or PDF (.pdf) files are accepted.",
        )

    max_bytes: int = request.app.state.knowledge_upload_max_bytes
    content = await file.read()
    if len(content) > max_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"File exceeds the maximum allowed size of {max_bytes // 1024} KB.",
        )

    is_pdf = filename.lower().endswith(".pdf")
    knowledge_dir: Path = request.app.state.knowledge_dir
    dest = knowledge_dir / filename

    if is_pdf:
        dest.write_bytes(content)
        logger.info("Knowledge PDF saved: %s (%d bytes)", filename, len(content))

        from app.rag.pdf_extractor import extract_text_from_pdf
        try:
            extracted_text = extract_text_from_pdf(dest)
        except Exception as exc:
            dest.unlink(missing_ok=True)
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=f"Could not extract text from PDF: {exc}",
            )
        if not extracted_text.strip():
            dest.unlink(missing_ok=True)
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=(
                    "No text could be extracted from this PDF. "
                    "Image-only or scanned PDFs are not supported."
                ),
            )
        pii_found = _scan_for_pii(extracted_text)
    else:
        try:
            text = content.decode("utf-8")
        except UnicodeDecodeError:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="File could not be decoded as UTF-8 text.",
            )
        if not text.strip():
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="File is empty.",
            )
        pii_found = _scan_for_pii(text)
        dest.write_text(text, encoding="utf-8")
        logger.info("Knowledge file saved: %s (%d bytes)", filename, len(content))

    if pii_found:
        dest.unlink(missing_ok=True)
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=(
                f"File contains potential PII ({', '.join(pii_found)}) and cannot be indexed. "
                "Redact sensitive data before uploading."
            ),
        )

    # Parse user-supplied metadata
    tags_list   = [t.strip() for t in tags.split(",") if t.strip()] if tags else []
    scopes_list = [s.strip() for s in allowed_scopes.split(",") if s.strip()] if allowed_scopes else []
    user_metadata = DocumentMetadata(
        source=filename,
        title=title.strip(),
        description=description.strip(),
        category=category.strip().lower(),
        tags=tags_list,
        effective_date=effective_date.strip() or None,
        confidence=confidence.strip() or "high",
        source_url=source_url.strip(),
        uploaded_by=user.username,
    )

    # Fire ingestion in the background — returns 202 immediately
    ingestion_service: KnowledgeIngestionService = request.app.state.ingestion_service
    vector_store: PgVectorStore = request.app.state.vector_store
    username = user.username

    async def _background_ingest() -> None:
        try:
            await ingestion_service.ingest_file(
                dest, uploaded_by=username, allowed_scopes=scopes_list
            )
            # Merge user-supplied metadata on top of LLM-extracted metadata
            # (user fields take precedence over LLM auto-detection)
            existing = await vector_store.get_document_metadata(filename)
            merged = DocumentMetadata(
                source=filename,
                title=user_metadata.title or (existing.title if existing else ""),
                description=user_metadata.description or (existing.description if existing else ""),
                category=user_metadata.category or (existing.category if existing else ""),
                tags=user_metadata.tags or (existing.tags if existing else []),
                effective_date=user_metadata.effective_date or (existing.effective_date if existing else None),
                confidence=user_metadata.confidence,
                source_url=user_metadata.source_url or (existing.source_url if existing else ""),
                uploaded_by=username,
            )
            await vector_store.upsert_document_metadata(merged)
            await vector_store.ensure_vector_index()
            logger.info("Background ingestion complete: %s", filename)
        except Exception:
            logger.exception("Background ingestion failed for '%s'", filename)

    asyncio.create_task(_background_ingest())

    return UploadAccepted(filename=filename, status="indexing")


@router.get("/documents/{filename}/status", response_model=DocumentStatus)
async def document_status(
    filename: str,
    request: Request,
    _user: UserRecord = Depends(require_scopes(ADMIN)),
) -> DocumentStatus:
    """Check whether a document has been fully indexed.

    Returns ``status: "ready"`` once a version record exists in the DB,
    ``status: "indexing"`` if the file exists on disk but hasn't been ingested yet,
    or ``status: "not_found"`` if the file doesn't exist at all.
    """
    if not _SAFE_FILENAME.match(filename):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Invalid filename.",
        )
    knowledge_dir: Path = request.app.state.knowledge_dir
    file_path = knowledge_dir / filename

    vector_store: PgVectorStore = request.app.state.vector_store
    version = await vector_store.get_last_version(filename)

    if version:
        return DocumentStatus(
            filename=filename,
            status="ready",
            chunks_indexed=version.chunk_count,
        )
    if file_path.exists():
        return DocumentStatus(filename=filename, status="indexing", chunks_indexed=0)
    return DocumentStatus(filename=filename, status="not_found", chunks_indexed=0)


@router.delete(
    "/documents/{filename}",
    response_model=DeleteResult,
    status_code=status.HTTP_200_OK,
)
async def delete_document(
    filename: str,
    request: Request,
    _user: UserRecord = Depends(require_scopes(ADMIN)),
) -> DeleteResult:
    """Remove a knowledge document from disk and purge its chunks from the vector store."""
    if not _SAFE_FILENAME.match(filename):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Invalid filename. Only .txt or .pdf filenames are accepted.",
        )

    knowledge_dir: Path = request.app.state.knowledge_dir
    target = knowledge_dir / filename
    if not target.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Document '{filename}' not found.",
        )

    target.unlink()
    logger.info("Knowledge file deleted: %s", filename)

    vector_store: PgVectorStore = request.app.state.vector_store
    chunks_removed = await vector_store.delete_by_source(filename)
    await vector_store.ensure_vector_index()

    # Invalidate cached responses that may have used this document
    cache = getattr(request.app.state, "response_cache", None)
    if cache:
        await cache.invalidate_document(filename)

    return DeleteResult(filename=filename, deleted=True, chunks_removed=chunks_removed)
