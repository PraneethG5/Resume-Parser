"""Plain-text (.txt) resume extractor."""

from __future__ import annotations

from pathlib import Path

from charset_normalizer import from_bytes

from resume_parser.ingestion.base import ExtractedDocument, TextLine
from resume_parser.ingestion.normalizer import normalize_document_text, normalize_line_text


def extract_txt(source: str | Path | bytes, filename: str | None = None) -> ExtractedDocument:
    """Extract and normalize text from a .txt file path or raw bytes."""
    warnings: list[str] = []
    if isinstance(source, (str, Path)):
        path = Path(source)
        filename = filename or path.name
        raw_bytes = path.read_bytes()
    else:
        raw_bytes = source

    try:
        raw_text = raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError:
        best = from_bytes(raw_bytes).best()
        if best is not None:
            raw_text = str(best)
            warnings.append(f"Decoded text using detected encoding '{best.encoding}'.")
        else:
            raw_text = raw_bytes.decode("utf-8", errors="replace")
            warnings.append("Fallback UTF-8 decoding with replacement characters.")

    normalized_text = normalize_document_text(raw_text)
    lines = [
        TextLine(text=normalize_line_text(line), page=1, source="txt")
        for line in raw_text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
        if normalize_line_text(line)
    ]

    return ExtractedDocument(
        filename=filename,
        file_type="txt",
        raw_text=raw_text,
        normalized_text=normalized_text,
        lines=lines,
        page_count=1,
        warnings=warnings,
    )
