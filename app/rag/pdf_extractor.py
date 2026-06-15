from __future__ import annotations

import logging
from pathlib import Path

logger = logging.getLogger(__name__)


def extract_text_from_pdf(path: Path) -> str:
    """Extract all text from a PDF file using pypdf.

    Pages are joined with double newlines so the chunker treats each page
    break as a natural paragraph boundary.

    Returns:
        Extracted plain text (may be empty for image-only/scanned PDFs).

    Raises:
        ImportError: if pypdf is not installed.
        Exception:   propagated for callers to handle (e.g. corrupt file).
    """
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise ImportError(
            "pypdf is required for PDF ingestion. "
            "Install it with: pip install 'pypdf>=4.0.0'"
        ) from exc

    reader = PdfReader(str(path))
    pages: list[str] = []
    for page_num, page in enumerate(reader.pages, start=1):
        try:
            text = page.extract_text() or ""
        except Exception:
            logger.warning(
                "Could not extract text from page %d of '%s' — skipping page.",
                page_num, path.name,
            )
            text = ""
        if text.strip():
            pages.append(text.strip())

    full_text = "\n\n".join(pages)
    if not full_text.strip():
        logger.warning(
            "No text extracted from '%s'. "
            "The file may be image-only or scanned — OCR is not supported.",
            path.name,
        )
    return full_text
