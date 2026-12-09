"""End-to-end tests for the parse_resume pipeline."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pymupdf
from docx import Document

from resume_parser import ParsedResume, parse_resume, parse_resume_text


def test_parse_resume_two_column_pdf_end_to_end(tmp_path: Path) -> None:
    pdf_path = tmp_path / "full_resume.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)

    page.insert_text((50, 50), "PRIYA SHARMA", fontsize=18, fontname="hebo")
    page.insert_text(
        (50, 72),
        "priya.sharma@example.com | +1-415-555-0192 | San Francisco, CA | github.com/priyasharma",
        fontsize=10,
        fontname="helv",
    )

    left_lines = [
        ("SKILLS", 12, "hebo", 120),
        ("Python, PyTorch, spaCy", 10, "helv", 138),
        ("FastAPI, Docker, k8s, AWS", 10, "helv", 154),
        ("PostgreSQL, SQL", 10, "helv", 170),
        ("EDUCATION", 12, "hebo", 205),
        ("M.S. in Computer Science", 10, "helv", 223),
        ("UC Berkeley, 2020 | GPA: 3.9/4.0", 10, "helv", 239),
        ("CERTIFICATIONS", 12, "hebo", 275),
        ("AWS Solutions Architect", 10, "helv", 293),
    ]
    for text, size, font, y in left_lines:
        page.insert_text((50, y), text, fontsize=size, fontname=font)

    right_lines = [
        ("EXPERIENCE", 12, "hebo", 120),
        ("Senior NLP Engineer | NovaTech | Jan 2022 - Present", 10, "hebo", 138),
        ("- Built custom entity extraction pipelines with spaCy", 10, "helv", 154),
        ("- Deployed REST APIs with FastAPI and Docker", 10, "helv", 170),
        ("ML Engineer | DataForge | Jun 2020 - Dec 2021", 10, "hebo", 204),
        ("- Trained PyTorch semantic search models", 10, "helv", 220),
    ]
    for text, size, font, y in right_lines:
        page.insert_text((285, y), text, fontsize=size, fontname=font)

    doc.save(str(pdf_path))
    doc.close()

    parsed = parse_resume(pdf_path, reference_date=date(2025, 1, 1))
    assert isinstance(parsed, ParsedResume)
    assert parsed.contact.full_name == "Priya Sharma"
    assert parsed.contact.email == "priya.sharma@example.com"
    assert parsed.contact.github == "https://github.com/priyasharma"
    assert len(parsed.experience) == 2
    assert parsed.total_experience_years == 4.67
    assert len(parsed.education) == 1
    assert parsed.education[0].degree == "M.S."
    assert parsed.education[0].gpa == "3.9/4.0"
    skill_names = {s.canonical_name for s in parsed.skills}
    assert {"Python", "PyTorch", "spaCy", "FastAPI", "Docker", "Kubernetes", "AWS", "PostgreSQL"} <= skill_names
    assert parsed.certifications == ["AWS Solutions Architect"]
    assert parsed.confidence_scores["overall"] > 0.7


def test_parse_resume_docx_with_tables(tmp_path: Path) -> None:
    docx_path = tmp_path / "candidate.docx"
    doc = Document()
    doc.sections[0].header.paragraphs[0].text = "Marcus Chen | marcus@example.com | Austin, TX"

    doc.add_paragraph().add_run("SUMMARY").bold = True
    doc.add_paragraph("Backend systems engineer specializing in Python and cloud infrastructure.")

    doc.add_paragraph().add_run("SKILLS").bold = True
    tbl = doc.add_table(rows=1, cols=2)
    tbl.cell(0, 0).text = "Core"
    tbl.cell(0, 1).text = "Python, Go, Kubernetes, Terraform"

    doc.add_paragraph().add_run("EXPERIENCE").bold = True
    doc.add_paragraph("Staff Engineer | CloudScale | 2021 - 2023")
    doc.add_paragraph("- Architected Go microservices on Kubernetes.")

    doc.save(str(docx_path))

    parsed = parse_resume(docx_path)
    assert parsed.contact.full_name == "Marcus Chen"
    assert parsed.contact.email == "marcus@example.com"
    assert "Backend systems engineer" in (parsed.summary or "")
    assert len(parsed.experience) == 1
    assert parsed.experience[0].company == "CloudScale"
    assert parsed.total_experience_years == 3.0
    assert {"Python", "Go", "Kubernetes", "Terraform"} <= {s.canonical_name for s in parsed.skills}


def test_parse_resume_text_empty_warns() -> None:
    parsed = parse_resume_text("   \n  ", filename="empty.txt")
    assert parsed.parsing_warnings
    assert parsed.confidence_scores["overall"] == 0.0
