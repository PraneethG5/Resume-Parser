"""Tests for layout-aware ingestion and text normalization."""

from __future__ import annotations

from pathlib import Path

import pymupdf
import pytest
from docx import Document

from resume_parser.ingestion import extract_document
from resume_parser.ingestion.normalizer import normalize_document_text, normalize_line_text


def _build_two_column_pdf(path: Path) -> None:
    """Create a realistic PDF with a full-width header and two distinct columns below."""
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)

    # Full-width top header
    page.insert_text((50, 50), "PRIYA SHARMA", fontsize=18, fontname="hebo")
    page.insert_text(
        (50, 72),
        "priya.sharma@example.com | +1-415-555-0192 | San Francisco, CA",
        fontsize=10,
        fontname="helv",
    )

    # Left column (x ~ 50..220)
    left_lines = [
        ("SKILLS", 12, "hebo", 120),
        ("Python, PyTorch, spaCy", 10, "helv", 138),
        ("FastAPI, Docker, AWS", 10, "helv", 154),
        ("SQL, PostgreSQL", 10, "helv", 170),
        ("EDUCATION", 12, "hebo", 205),
        ("M.S. Computer Science", 10, "helv", 223),
        ("UC Berkeley, 2021", 10, "helv", 239),
        ("CERTIFICATIONS", 12, "hebo", 275),
        ("AWS Solutions Architect", 10, "helv", 293),
    ]
    for text, size, font, y in left_lines:
        page.insert_text((50, y), text, fontsize=size, fontname=font)

    # Right column (x ~ 270..550)
    right_lines = [
        ("EXPERIENCE", 12, "hebo", 120),
        ("Senior NLP Engineer | NovaTech", 10, "hebo", 138),
        ("Jan 2022 - Present", 9, "helv", 154),
        ("- Built custom entity extraction models", 10, "helv", 170),
        ("- Reduced inference latency by 40%", 10, "helv", 186),
        ("ML Engineer | DataForge", 10, "hebo", 220),
        ("Jun 2020 - Dec 2021", 9, "helv", 236),
        ("- Deployed semantic search pipelines", 10, "helv", 252),
        ("- Automated document classification", 10, "helv", 268),
    ]
    for text, size, font, y in right_lines:
        page.insert_text((270, y), text, fontsize=size, fontname=font)

    doc.save(str(path))
    doc.close()


def _build_single_column_pdf(path: Path) -> None:
    """Create a classic single-column PDF with right-aligned dates and bullet points."""
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    page.insert_text((50, 55), "MARCUS CHEN", fontsize=16, fontname="hebo")
    page.insert_text((50, 75), "marcus.chen@example.com", fontsize=10, fontname="helv")
    page.insert_text((50, 110), "EXPERIENCE", fontsize=12, fontname="hebo")
    page.insert_text((50, 130), "Backend Engineer, CloudScale", fontsize=10, fontname="hebo")
    page.insert_text((440, 130), "2021 - Present", fontsize=10, fontname="helv")
    page.insert_text(
        (50, 148),
        "\u00b7 Designed distributed APIs and efficient caching layers.",
        fontsize=10,
        fontname="helv",
    )
    doc.save(str(path))
    doc.close()


def _build_sample_docx(path: Path) -> None:
    """Create a DOCX resume with header contact info, headings, and a skills table."""
    doc = Document()
    header = doc.sections[0].header
    header.paragraphs[0].text = "Elena Rostova | elena@example.com | github.com/erostova"

    p_summary = doc.add_paragraph()
    run_h = p_summary.add_run("SUMMARY")
    run_h.bold = True
    doc.add_paragraph("Applied Scientist focused on NLP and information extraction.")

    p_skills = doc.add_paragraph()
    p_skills.add_run("SKILLS").bold = True
    table = doc.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "Languages"
    table.cell(0, 1).text = "Python, TypeScript, SQL"
    table.cell(1, 0).text = "Frameworks"
    table.cell(1, 1).text = "spaCy, PyTorch, FastAPI"

    doc.save(str(path))


def test_normalizer_repairs_ligatures_bullets_and_hyphens() -> None:
    raw = "Ef\ufb01cient work\u2014great results.\r\n\u2022 Built pipe-\nlines with\u00a0spaCy.\n\n\n\nNext"
    norm = normalize_document_text(raw)
    assert "Efficient work-great results." in norm
    assert "- Built pipelines with spaCy." in norm
    assert "\n\n\n" not in norm
    assert normalize_line_text("  \u25cf  FastAPI  ") == "- FastAPI"


def test_extract_two_column_pdf_preserves_reading_order(tmp_path: Path) -> None:
    pdf_path = tmp_path / "two_col.pdf"
    _build_two_column_pdf(pdf_path)

    doc = extract_document(pdf_path)
    text = doc.normalized_text

    assert doc.file_type == "pdf"
    assert "PRIYA SHARMA" in text

    # Left column must finish before right column begins (no interleaved lines)
    idx_skills = text.index("SKILLS")
    idx_cert = text.index("AWS Solutions Architect")
    idx_exp = text.index("EXPERIENCE")
    idx_nova = text.index("Senior NLP Engineer | NovaTech")
    assert idx_skills < idx_cert < idx_exp < idx_nova

    # Verify bold metadata is preserved for headings
    bold_texts = {ln.text for ln in doc.lines if ln.is_bold}
    assert "PRIYA SHARMA" in bold_texts
    assert "SKILLS" in bold_texts
    assert "EXPERIENCE" in bold_texts


def test_extract_single_column_pdf_merges_same_row_dates(tmp_path: Path) -> None:
    pdf_path = tmp_path / "single_col.pdf"
    _build_single_column_pdf(pdf_path)

    doc = extract_document(pdf_path)
    assert "Backend Engineer, CloudScale 2021 - Present" in doc.normalized_text
    assert "- Designed distributed APIs and efficient caching layers." in doc.normalized_text


def test_extract_docx_with_header_and_table(tmp_path: Path) -> None:
    docx_path = tmp_path / "resume.docx"
    _build_sample_docx(docx_path)

    doc = extract_document(docx_path)
    assert doc.file_type == "docx"
    assert "elena@example.com" in doc.normalized_text
    assert "SUMMARY" in doc.normalized_text
    assert "spaCy, PyTorch, FastAPI" in doc.normalized_text
    assert any(ln.source == "docx_header" for ln in doc.lines)
    assert any(ln.source == "docx_table" for ln in doc.lines)


def test_extract_txt_and_bytes_dispatch(tmp_path: Path) -> None:
    txt_path = tmp_path / "resume.txt"
    content = "Jordan Lee\njordan@example.com\n\nEXPERIENCE\n• Software Engineer\n"
    txt_path.write_bytes(content.encode("utf-8"))

    doc_from_path = extract_document(txt_path)
    assert doc_from_path.file_type == "txt"
    assert "- Software Engineer" in doc_from_path.normalized_text

    doc_from_bytes = extract_document(content.encode("utf-8"), filename="in_memory.txt")
    assert doc_from_bytes.filename == "in_memory.txt"
    assert doc_from_bytes.normalized_text == doc_from_path.normalized_text


def test_unsupported_extension_raises(tmp_path: Path) -> None:
    bad_file = tmp_path / "resume.xyz"
    bad_file.write_text("hello", encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported file type"):
        extract_document(bad_file)
