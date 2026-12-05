"""Unified ingestion entry point for PDF, DOCX, and TXT resumes."""

from __future__ import annotations

from pathlib import Path

from resume_parser.ingestion.base import ExtractedDocument, TextLine
from resume_parser.ingestion.docx_extractor import extract_docx
from resume_parser.ingestion.pdf_extractor import extract_pdf
from resume_parser.ingestion.txt_extractor import extract_txt

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt"}


def extract_document(
    source: str | Path | bytes,
    filename: str | None = None,
) -> ExtractedDocument:
    """Detect format and extract normalized text + layout metadata from a resume."""
    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.exists():
            raise FileNotFoundError(f"Resume file not found: {path}")
        resolved_name = filename or path.name
        ext = path.suffix.lower()
    else:
        if not filename:
            raise ValueError("filename is required when passing raw bytes.")
        resolved_name = filename
        ext = Path(filename).suffix.lower()

    if ext == ".pdf":
        return extract_pdf(source, filename=resolved_name)
    if ext == ".docx":
        return extract_docx(source, filename=resolved_name)
    if ext == ".txt":
        return extract_txt(source, filename=resolved_name)

    raise ValueError(
        f"Unsupported file type '{ext}'. Supported formats: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
    )


__all__ = [
    "ExtractedDocument",
    "SUPPORTED_EXTENSIONS",
    "TextLine",
    "extract_document",
    "extract_docx",
    "extract_pdf",
    "extract_txt",
]
