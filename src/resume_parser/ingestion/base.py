"""Base data structures for document ingestion."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class TextLine:
    """A single extracted line of text with optional layout and styling metadata."""

    text: str
    page: int = 1
    x0: float = 0.0
    y0: float = 0.0
    x1: float = 0.0
    y1: float = 0.0
    font_size: Optional[float] = None
    is_bold: bool = False
    source: str = "unknown"


@dataclass
class ExtractedDocument:
    """Unified output from PDF, DOCX, or TXT ingestion."""

    filename: Optional[str]
    file_type: str
    raw_text: str
    normalized_text: str
    lines: list[TextLine] = field(default_factory=list)
    page_count: int = 1
    warnings: list[str] = field(default_factory=list)
