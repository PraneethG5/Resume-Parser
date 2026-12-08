"""Tests for hybrid resume section segmentation."""

from __future__ import annotations

from resume_parser.ingestion.base import ExtractedDocument, TextLine
from resume_parser.nlp.sectioner import classify_heading, sections_to_dict, segment_sections
from resume_parser.schemas import SectionType


def test_classify_heading_exact_and_fuzzy() -> None:
    assert classify_heading(TextLine(text="EXPERIENCE"))[0] == SectionType.EXPERIENCE
    assert classify_heading(TextLine(text="Technical Skills:"))[0] == SectionType.SKILLS
    assert classify_heading(TextLine(text="Academic Background", is_bold=True))[0] == SectionType.EDUCATION
    assert classify_heading(TextLine(text="PROFFESIONAL EXPERIENCE", is_bold=True))[0] == SectionType.EXPERIENCE


def test_classify_heading_rejects_prose_and_dates() -> None:
    assert classify_heading(TextLine(text="Experience with Python and distributed systems")) is None
    assert classify_heading(TextLine(text="- Built skills matrix for engineering teams")) is None
    assert classify_heading(TextLine(text="Experience 2020 - 2024")) is None
    assert classify_heading(TextLine(text="contact@experience.com")) is None


def test_segment_sections_preserves_header_and_merges_dict() -> None:
    doc = ExtractedDocument(
        filename="sample.pdf",
        file_type="pdf",
        raw_text="",
        normalized_text="",
        lines=[
            TextLine(text="Priya Sharma", font_size=18.0, is_bold=True),
            TextLine(text="priya@example.com | San Francisco, CA", font_size=10.0),
            TextLine(text="Professional Summary", font_size=12.0, is_bold=True),
            TextLine(text="Senior NLP engineer with 5 years of experience.", font_size=10.0),
            TextLine(text="Work History", font_size=12.0, is_bold=True),
            TextLine(text="ML Engineer | NovaTech", font_size=10.0, is_bold=True),
            TextLine(text="- Built entity extraction pipelines.", font_size=10.0),
            TextLine(text="Core Competencies", font_size=12.0, is_bold=True),
            TextLine(text="Python, spaCy, PyTorch", font_size=10.0),
        ],
    )

    sections = segment_sections(doc)
    types = [sec.section_type for sec in sections]
    assert types == [
        SectionType.HEADER,
        SectionType.SUMMARY,
        SectionType.EXPERIENCE,
        SectionType.SKILLS,
    ]

    mapped = sections_to_dict(sections)
    assert "Priya Sharma" in mapped["header"]
    assert "Senior NLP engineer" in mapped["summary"]
    assert "NovaTech" in mapped["experience"]
    assert "Python, spaCy, PyTorch" in mapped["skills"]


def test_segment_sections_from_plain_text() -> None:
    text = (
        "Jordan Lee\n"
        "jordan@example.com\n\n"
        "EDUCATION\n"
        "B.S. Computer Science, Stanford University\n\n"
        "PROJECTS\n"
        "Resume Parser - Hybrid NLP pipeline\n"
    )
    sections = segment_sections(text)
    mapped = sections_to_dict(sections)
    assert "Jordan Lee" in mapped["header"]
    assert "Stanford University" in mapped["education"]
    assert "Resume Parser" in mapped["projects"]
