"""Word (.docx) resume extractor preserving paragraph and table order."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path

from docx import Document
from docx.oxml.table import CT_Tbl
from docx.oxml.text.paragraph import CT_P
from docx.table import Table
from docx.text.paragraph import Paragraph

from resume_parser.ingestion.base import ExtractedDocument, TextLine
from resume_parser.ingestion.normalizer import normalize_document_text, normalize_line_text

def _paragraph_metadata(paragraph: Paragraph) -> tuple[float | None, bool]:
    """Infer representative font size and boldness from paragraph runs."""
    font_sizes: list[float] = []
    bold_chars = 0
    total_chars = 0

    for run in paragraph.runs:
        text = run.text.strip()
        if not text:
            continue
        length = len(text)
        total_chars += length
        if run.bold:
            bold_chars += length
        if run.font and run.font.size:
            font_sizes.append(float(run.font.size.pt))

    avg_size = (sum(font_sizes) / len(font_sizes)) if font_sizes else None
    is_bold = total_chars > 0 and (bold_chars / total_chars) >= 0.6
    if not is_bold and paragraph.style and paragraph.style.name:
        style_name = paragraph.style.name.lower()
        if "heading" in style_name or "title" in style_name:
            is_bold = True
    return avg_size, is_bold

def _extract_table_lines(table: Table, seen_cell_ids: set[int]) -> list[TextLine]:
    """Extract lines from a DOCX table row-by-row, avoiding merged-cell duplicates."""
    lines: list[TextLine] = []
    for row in table.rows:
        row_parts: list[str] = []
        row_bold = False
        row_size: float | None = None

        for cell in row.cells:
            cell_id = id(cell._tc)
            if cell_id in seen_cell_ids:
                continue
            seen_cell_ids.add(cell_id)

            cell_lines: list[str] = []
            for p in cell.paragraphs:
                txt = normalize_line_text(p.text)
                if txt:
                    cell_lines.append(txt)
                    sz, bld = _paragraph_metadata(p)
                    if sz and row_size is None:
                        row_size = sz
                    if bld:
                        row_bold = True
            for nested in cell.tables:
                nested_lines = _extract_table_lines(nested, seen_cell_ids)
                lines.extend(nested_lines)

            if cell_lines:
                row_parts.extend(cell_lines)

        for part in row_parts:
            lines.append(
                TextLine(
                    text=part,
                    page=1,
                    font_size=row_size,
                    is_bold=row_bold,
                    source="docx_table",
                )
            )
    return lines

def extract_docx(source: str | Path | bytes, filename: str | None = None) -> ExtractedDocument:
    """Extract text and styling metadata from a .docx file or bytes."""
    if isinstance(source, (str, Path)):
        path = Path(source)
        filename = filename or path.name
        doc = Document(str(path))
    else:
        doc = Document(BytesIO(source))

    lines: list[TextLine] = []
    seen_header_texts: set[str] = set()

    # Extract headers first (candidates often put contact details here)
    for section in doc.sections:
        for p in section.header.paragraphs:
            txt = normalize_line_text(p.text)
            if txt and txt not in seen_header_texts:
                seen_header_texts.add(txt)
                font_size, is_bold = _paragraph_metadata(p)
                lines.append(
                    TextLine(
                        text=txt,
                        page=1,
                        font_size=font_size,
                        is_bold=is_bold,
                        source="docx_header",
                    )
                )

    seen_cell_ids: set[int] = set()
    for child in doc.element.body.iterchildren():
        if isinstance(child, CT_P):
            p = Paragraph(child, doc)
            for subline in p.text.splitlines():
                txt = normalize_line_text(subline)
                if txt:
                    font_size, is_bold = _paragraph_metadata(p)
                    lines.append(
                        TextLine(
                            text=txt,
                            page=1,
                            font_size=font_size,
                            is_bold=is_bold,
                            source="docx_paragraph",
                        )
                    )
        elif isinstance(child, CT_Tbl):
            tbl = Table(child, doc)
            lines.extend(_extract_table_lines(tbl, seen_cell_ids))

    raw_text = "\n".join(line.text for line in lines)
    normalized_text = normalize_document_text(raw_text)

    return ExtractedDocument(
        filename=filename,
        file_type="docx",
        raw_text=raw_text,
        normalized_text=normalized_text,
        lines=lines,
        page_count=1,
        warnings=[],
    )
