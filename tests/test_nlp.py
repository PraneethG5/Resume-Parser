"""Tests for contact extraction and spaCy NER + EntityRuler."""

from __future__ import annotations

from pathlib import Path

import pymupdf

from resume_parser.ingestion import extract_document
from resume_parser.nlp import extract_contact, extract_entities, segment_sections


def test_extract_contact_all_fields() -> None:
    resume_text = (
        "PRIYA SHARMA\n"
        "San Francisco, CA | +1 (415) 555-0192 | priya.sharma@example.com\n"
        "linkedin.com/in/priyasharma | https://github.com/priyasharma | https://priyasharma.dev\n\n"
        "SUMMARY\n"
        "NLP Engineer specializing in information extraction.\n"
    )
    sections = segment_sections(resume_text)
    contact = extract_contact(resume_text, sections=sections)

    assert contact.full_name == "Priya Sharma"
    assert contact.email == "priya.sharma@example.com"
    assert contact.phone is not None and "415" in contact.phone
    assert contact.location == "San Francisco, CA"
    assert contact.linkedin == "https://linkedin.com/in/priyasharma"
    assert contact.github == "https://github.com/priyasharma"
    assert contact.portfolio == "https://priyasharma.dev"


def test_extract_contact_ignores_job_titles_above_name() -> None:
    resume_text = (
        "Senior Software Engineer\n"
        "Marcus Chen\n"
        "marcus.chen@cloudscale.io\n"
        "Austin, TX\n"
    )
    contact = extract_contact(resume_text)
    assert contact.full_name == "Marcus Chen"
    assert contact.email == "marcus.chen@cloudscale.io"
    assert contact.location == "Austin, TX"


def test_extract_entities_custom_patterns_and_spacy_ner() -> None:
    sample = (
        "Elena Rostova worked at OpenAI from Jan 2022 - Present in Seattle, WA. "
        "She earned a B.S. in Computer Science and holds AWS Certified Solutions Architect."
    )
    entities = extract_entities(sample)
    labels = {ent.label for ent in entities}
    texts_by_label: dict[str, list[str]] = {}
    for ent in entities:
        texts_by_label.setdefault(ent.label, []).append(ent.text)

    assert "DATE_RANGE" in labels
    assert any("Jan 2022 - Present" in t for t in texts_by_label["DATE_RANGE"])
    assert "DEGREE" in labels
    assert any("B.S." in t for t in texts_by_label["DEGREE"])
    assert "CERTIFICATION" in labels
    assert any("AWS Certified" in t for t in texts_by_label["CERTIFICATION"])
    assert any(ent.label in {"ORG", "PERSON", "GPE"} for ent in entities)

    for ent in entities:
        assert sample[ent.start_char : ent.end_char].strip() == ent.text


def test_end_to_end_pdf_to_sections_and_contact(tmp_path: Path) -> None:
    pdf_path = tmp_path / "candidate.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    page.insert_text((50, 50), "Aarav Patel", fontsize=18, fontname="hebo")
    page.insert_text(
        (50, 72),
        "aarav.patel@example.com | +91 98765 43210 | Bengaluru, India",
        fontsize=10,
        fontname="helv",
    )
    page.insert_text((50, 105), "EXPERIENCE", fontsize=12, fontname="hebo")
    page.insert_text((50, 125), "Data Scientist, FinEdge (Mar 2021 - Present)", fontsize=10, fontname="hebo")
    page.insert_text((50, 145), "EDUCATION", fontsize=12, fontname="hebo")
    page.insert_text((50, 165), "M.Tech Computer Science, IIT Bombay (2019 - 2021)", fontsize=10, fontname="helv")
    doc.save(str(pdf_path))
    doc.close()

    extracted = extract_document(pdf_path)
    sections = segment_sections(extracted)
    contact = extract_contact(extracted.normalized_text, sections=sections)
    entities = extract_entities(extracted.normalized_text)

    assert contact.full_name == "Aarav Patel"
    assert contact.email == "aarav.patel@example.com"
    assert contact.location == "Bengaluru, India"
    assert any(ent.label == "DEGREE" and "M.Tech" in ent.text for ent in entities)
    assert any(ent.label == "DATE_RANGE" for ent in entities)
