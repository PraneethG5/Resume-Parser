
from __future__ import annotations

from io import BytesIO
from pathlib import Path

import pymupdf
from pypdf import PdfReader

from resume_parser.ingestion.base import ExtractedDocument, TextLine
from resume_parser.ingestion.normalizer import normalize_document_text, normalize_line_text


def _is_span_bold(span: dict) -> bool:
    """Detect boldness from PDF font flags or font name."""
    flags = int(span.get("flags", 0))
    font_name = str(span.get("font", "")).lower()
    return bool(flags & 16) or any(tok in font_name for tok in ("bold", "black", "heavy", "demi", "semibold"))


def _merge_same_baseline_lines(lines: list[TextLine], y_tolerance: float = 3.0) -> list[TextLine]:
    """Sort lines top-to-bottom and merge spans sitting on the same visual row."""
    if not lines:
        return []

    ordered = sorted(lines, key=lambda ln: (round(ln.y0 / y_tolerance), ln.x0))
    merged: list[TextLine] = []

    for current in ordered:
        if (
            merged
            and merged[-1].page == current.page
            and abs(merged[-1].y0 - current.y0) <= y_tolerance
            and current.x0 >= merged[-1].x0
        ):
            prev = merged[-1]
            combined_text = normalize_line_text(f"{prev.text} {current.text}")
            merged[-1] = TextLine(
                text=combined_text,
                page=prev.page,
                x0=min(prev.x0, current.x0),
                y0=min(prev.y0, current.y0),
                x1=max(prev.x1, current.x1),
                y1=max(prev.y1, current.y1),
                font_size=prev.font_size or current.font_size,
                is_bold=prev.is_bold,
                source=prev.source,
            )
        else:
            merged.append(current)
    return merged


def _detect_two_column_split(
    lines: list[TextLine], page_width: float, page_height: float
) -> tuple[float, float] | None:
 
    if len(lines) < 8 or page_width <= 0 or page_height <= 0:
        return None

    best_score = -1.0
    best_split: tuple[float, float] | None = None

    for step in range(28, 66, 2):
        x_split = page_width * (step / 100.0)
        crossing = [ln for ln in lines if ln.x0 < x_split - 8 and ln.x1 > x_split + 8]

        if crossing:
            max_cross_y = max(ln.y1 for ln in crossing)
            if max_cross_y > page_height * 0.35:
                non_top_crossing = [ln for ln in crossing if ln.y0 > page_height * 0.25]
                if len(non_top_crossing) > 2:
                    continue
            y_cut = max(ln.y1 for ln in crossing if ln.y0 <= page_height * 0.35) if any(
                ln.y0 <= page_height * 0.35 for ln in crossing
            ) else 0.0
        else:
            y_cut = 0.0

        body = [ln for ln in lines if ln.y0 >= y_cut - 1.0]
        left = [ln for ln in body if ln.x1 <= x_split + 8]
        right = [ln for ln in body if ln.x0 >= x_split - 8]

        if len(left) < 4 or len(right) < 4:
            continue

        right_chars = sum(len(ln.text) for ln in right)
        left_chars = sum(len(ln.text) for ln in left)
        if right_chars < 60 or left_chars < 60:
            continue

        left_span = max(ln.y1 for ln in left) - min(ln.y0 for ln in left)
        right_span = max(ln.y1 for ln in right) - min(ln.y0 for ln in right)
        overlap_y = min(max(ln.y1 for ln in left), max(ln.y1 for ln in right)) - max(
            min(ln.y0 for ln in left), min(ln.y0 for ln in right)
        )
        if min(left_span, right_span) < 35.0 or overlap_y < 20.0:
            continue

        score = min(len(left), len(right)) + min(left_chars, right_chars) / 50.0
        if score > best_score:
            best_score = score
            best_split = (x_split, y_cut)

    return best_split


def _order_page_lines(lines: list[TextLine], page_width: float, page_height: float) -> list[TextLine]:
    """Order extracted lines in natural reading order, handling 1-col and 2-col layouts."""
    split = _detect_two_column_split(lines, page_width, page_height)
    if split is None:
        return _merge_same_baseline_lines(lines)

    x_split, y_cut = split
    header_lines = [ln for ln in lines if ln.y0 < y_cut - 1.0]
    body_lines = [ln for ln in lines if ln.y0 >= y_cut - 1.0]

    left_col: list[TextLine] = []
    right_col: list[TextLine] = []
    for ln in body_lines:
        mid_x = (ln.x0 + ln.x1) / 2.0
        if ln.x0 >= x_split - 8 or mid_x >= x_split:
            right_col.append(ln)
        else:
            left_col.append(ln)

    return (
        _merge_same_baseline_lines(header_lines)
        + _merge_same_baseline_lines(left_col)
        + _merge_same_baseline_lines(right_col)
    )


def _extract_with_pypdf(source: str | Path | bytes) -> tuple[list[TextLine], int]:
    """Fallback text extraction via pypdf when PyMuPDF finds no text."""
    reader = PdfReader(str(source) if isinstance(source, (str, Path)) else BytesIO(source))
    lines: list[TextLine] = []
    for idx, page in enumerate(reader.pages, start=1):
        txt = page.extract_text() or ""
        for raw_line in txt.splitlines():
            clean = normalize_line_text(raw_line)
            if clean:
                lines.append(TextLine(text=clean, page=idx, source="pypdf"))
    return lines, len(reader.pages)


_MAX_PDF_PAGES = 40


def extract_pdf(source: str | Path | bytes, filename: str | None = None) -> ExtractedDocument:
    """Extract layout-aware lines and styling metadata from a PDF file or bytes."""
    warnings: list[str] = []
    if isinstance(source, (str, Path)):
        path = Path(source)
        filename = filename or path.name
        doc = pymupdf.open(str(path))
    else:
        doc = pymupdf.open(stream=source, filetype="pdf")

    all_lines: list[TextLine] = []
    page_count = len(doc)

    try:
        if page_count > _MAX_PDF_PAGES:
            warnings.append(f"PDF has {page_count} pages; truncated to first {_MAX_PDF_PAGES} pages.")
        for page_idx, page in enumerate(doc, start=1):
            if page_idx > _MAX_PDF_PAGES:
                break
            page_dict = page.get_text("dict")
            page_lines: list[TextLine] = []

            for block in page_dict.get("blocks", []):
                if block.get("type") != 0:
                    continue
                for line in block.get("lines", []):
                    spans = line.get("spans", [])
                    raw_parts: list[str] = []
                    sizes: list[float] = []
                    bold_chars = 0
                    total_chars = 0

                    for span in spans:
                        stext = span.get("text", "")
                        if not stext.strip():
                            raw_parts.append(stext)
                            continue
                        raw_parts.append(stext)
                        char_count = len(stext.strip())
                        total_chars += char_count
                        if _is_span_bold(span):
                            bold_chars += char_count
                        if span.get("size"):
                            sizes.append(float(span["size"]))

                    clean = normalize_line_text("".join(raw_parts))
                    if not clean:
                        continue

                    x0, y0, x1, y1 = line.get("bbox", (0.0, 0.0, 0.0, 0.0))
                    avg_size = (sum(sizes) / len(sizes)) if sizes else None
                    is_bold = total_chars > 0 and (bold_chars / total_chars) >= 0.6

                    page_lines.append(
                        TextLine(
                            text=clean,
                            page=page_idx,
                            x0=float(x0),
                            y0=float(y0),
                            x1=float(x1),
                            y1=float(y1),
                            font_size=avg_size,
                            is_bold=is_bold,
                            source="pdf",
                        )
                    )

            ordered = _order_page_lines(page_lines, page.rect.width, page.rect.height)
            all_lines.extend(ordered)
    finally:
        doc.close()

    if not all_lines:
        fallback_lines, fallback_pages = _extract_with_pypdf(source)
        if fallback_lines:
            all_lines = fallback_lines
            page_count = fallback_pages
            warnings.append("Used pypdf fallback extractor.")
        else:
            warnings.append(
                "No selectable text found in PDF (it may be a scanned image without OCR)."
            )

    raw_text = "\n".join(line.text for line in all_lines)
    normalized_text = normalize_document_text(raw_text)

    return ExtractedDocument(
        filename=filename,
        file_type="pdf",
        raw_text=raw_text,
        normalized_text=normalized_text,
        lines=all_lines,
        page_count=page_count,
        warnings=warnings,
    )
