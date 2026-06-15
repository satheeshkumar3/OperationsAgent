from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field


@dataclass
class VectorChunk:
    """A single storable + retrievable unit."""
    source: str               # filename / document id
    chunk_index: int          # 0-based position within the source document
    chunk_hash: str           # SHA-256 of the chunk text — used for dedup
    text: str                 # raw text content
    vector: list[float]       # embedding vector
    # Optional metadata (set on upload, stored in DB)
    uploaded_by: str = ""         # username who uploaded the document
    word_count: int = 0           # number of words in chunk text
    page_number: int | None = None  # PDF page number (None for .txt)
    section_heading: str = ""     # extracted section/heading for this chunk
    chunk_type: str = "body"      # title|definition|procedure|example|requirement|disclaimer|body
    paragraph_index: int = 0      # 0-based paragraph position within the document
    allowed_scopes: list[str] = field(default_factory=list)
    # Empty list = public (all authenticated users).
    # Non-empty = only users whose scopes overlap this list can retrieve the chunk.


@dataclass
class VersionRecord:
    """Most-recent ingestion record for a document."""
    source: str
    content_hash: str
    chunk_count: int


@dataclass
class DocumentMetadata:
    """Document-level metadata stored at upload time."""
    source: str
    title: str = ""
    description: str = ""
    category: str = ""           # KYC|AML|disputes|fees|procedures|accounts|compliance|other
    tags: list[str] = field(default_factory=list)
    effective_date: str | None = None   # ISO date string (YYYY-MM-DD)
    expiry_date: str | None = None      # ISO date string; None = still active
    language: str = "en"
    confidence: str = "high"            # high|medium|draft
    source_url: str = ""
    uploaded_by: str = ""


@dataclass
class DocumentSummary:
    """LLM-generated summary for a document version."""
    source: str
    content_hash: str
    full_summary: str                                        # ~200-word factual summary
    key_topics: list[str] = field(default_factory=list)     # ["KYC", "AML", ...]
    section_summaries: dict[str, str] = field(default_factory=dict)  # {section: summary}
    model_used: str = ""


@dataclass
class SearchResult:
    source: str
    chunk_index: int
    text: str
    score: float         # cosine similarity in [0, 1]


class VectorStore(ABC):
    """Minimal interface every vector store backend must implement."""

    @abstractmethod
    async def upsert(self, chunk: VectorChunk) -> None:
        """Insert or update *chunk* (keyed by source + chunk_index)."""

    @abstractmethod
    async def search(
        self,
        query_vector: list[float],
        limit: int = 4,
        user_scopes: list[str] | None = None,
    ) -> list[SearchResult]:
        """Return the *limit* most similar chunks the user is allowed to see."""

    @abstractmethod
    async def has_chunk(self, chunk_hash: str) -> bool:
        """Return True if a chunk with this SHA-256 hash is already stored."""

    @abstractmethod
    async def delete_by_source(self, source: str) -> int:
        """Delete all chunks belonging to *source* (filename).

        Returns the number of rows deleted.
        """

    @abstractmethod
    async def initialize(self) -> None:
        """Create backing tables / indexes if they do not already exist."""

    async def upsert_document_metadata(self, metadata: "DocumentMetadata") -> None:
        """Insert or update document-level metadata. No-op by default."""

    async def upsert_document_summary(self, summary: "DocumentSummary") -> None:
        """Insert or update an LLM-generated document summary. No-op by default."""

    async def get_document_metadata(self, source: str) -> "DocumentMetadata | None":
        """Return document metadata for *source*, or None."""
        return None

    async def get_document_summary(self, source: str) -> "DocumentSummary | None":
        """Return the latest LLM summary for *source*, or None."""
        return None

    async def list_document_metadata(self) -> "list[DocumentMetadata]":
        """Return metadata rows for all known documents."""
        return []

    async def get_last_version(self, source: str) -> "VersionRecord | None":
        """Return the most recent ingestion record for *source*, or None.

        Used to detect whether a re-uploaded file has changed content.
        Default is a no-op returning None; stores that support versioning override.
        """
        return None

    async def record_ingestion(
        self,
        source: str,
        chunk_count: int,
        content_hash: str,
    ) -> None:
        """Append an ingestion event to the document version log.

        Default is a no-op; stores that support versioning should override this.
        """

    @property
    def supports_hybrid(self) -> bool:
        """True when the store implements hybrid vector + keyword search."""
        return False

    async def hybrid_search(
        self,
        query_vector: list[float],
        query_text: str,
        limit: int = 4,
        user_scopes: list[str] | None = None,
    ) -> list[SearchResult]:
        """Hybrid vector + full-text search fused with RRF.

        Falls back to pure vector search for stores that don't override this.
        """
        return await self.search(query_vector, limit=limit)

    async def ensure_vector_index(self) -> None:
        """Rebuild / refresh the ANN index if the row count warrants it.

        Default is a no-op; backends that maintain explicit indexes
        (e.g. IVFFlat in pgvector) should override this.
        """
