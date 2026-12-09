"""End-to-end resume parsing pipeline orchestrator."""

from __future__ import annotations

from datetime import date
from pathlib import Path

from resume_parser.ingestion import ExtractedDocument, TextLine, extract_document
from resume_parser.ingestion.normalizer import normalize_document_text, normalize_line_text
from resume_parser.nlp.contact import extract_contact
from resume_parser.nlp.education import (
    parse_certifications,
    parse_education,
    parse_languages,
    parse_projects,
)
from resume_parser.nlp.experience import calculate_total_experience_years, parse_experience
from resume_parser.nlp.ner import extract_entities
from resume_parser.nlp.sectioner import DocumentSection, sections_to_dict, segment_sections
from resume_parser.nlp.skills import extract_skills
from resume_parser.schemas import ParsedResume, SectionType


def _merge_sections_by_type(
    sections: list[DocumentSection],
    target: SectionType,
) -> DocumentSection | None:
    matching = [sec for sec in sections if sec.section_type == target]
    if not matching:
        return None
    if len(matching) == 1:
        return matching[0]
    merged_lines: list[TextLine] = []
    for sec in matching:
        merged_lines.extend(sec.lines)
    return DocumentSection(
        section_type=target,
        heading=matching[0].heading,
        lines=merged_lines,
        confidence=sum(s.confidence for s in matching) / len(matching),
    )


def parse_extracted_document(
    doc: ExtractedDocument,
    model_name: str = "en_core_web_sm",
    reference_date: date | None = None,
) -> ParsedResume:
    """Run segmentation, NER, skill normalization, and structuring on an ExtractedDocument."""
    warnings = list(doc.warnings)
    normalized_text = doc.normalized_text

    if not normalized_text.strip():
        warnings.append("Document contains no extractable text.")
        return ParsedResume(
            source_filename=doc.filename,
            file_type=doc.file_type,
            raw_text=doc.raw_text,
            normalized_text=normalized_text,
            parsing_warnings=warnings,
            confidence_scores={"contact": 0.0, "sections": 0.0, "overall": 0.0},
        )

    sections = segment_sections(doc)
    raw_sections = sections_to_dict(sections)
    contact = extract_contact(normalized_text, sections=sections, model_name=model_name)
    entities = extract_entities(normalized_text, model_name=model_name)
    skills = extract_skills(normalized_text, sections=sections)

    summary_sec = _merge_sections_by_type(sections, SectionType.SUMMARY)
    exp_sec = _merge_sections_by_type(sections, SectionType.EXPERIENCE)
    edu_sec = _merge_sections_by_type(sections, SectionType.EDUCATION)
    proj_sec = _merge_sections_by_type(sections, SectionType.PROJECTS)
    cert_sec = _merge_sections_by_type(sections, SectionType.CERTIFICATIONS)
    lang_sec = _merge_sections_by_type(sections, SectionType.LANGUAGES)

    experience = parse_experience(exp_sec, model_name=model_name, reference_date=reference_date)
    total_years = calculate_total_experience_years(experience, reference_date=reference_date)
    education = parse_education(edu_sec, model_name=model_name)
    projects = parse_projects(proj_sec)
    certifications = parse_certifications(cert_sec)
    languages = parse_languages(lang_sec)

    if not any(sec.section_type != SectionType.HEADER for sec in sections):
        warnings.append("No standard section headings detected; structured extraction may be partial.")

    contact_hits = sum(1 for v in (contact.full_name, contact.email, contact.phone) if v)
    contact_conf = round(contact_hits / 3.0, 2)
    non_header_secs = [s for s in sections if s.section_type != SectionType.HEADER]
    section_conf = (
        round(sum(s.confidence for s in non_header_secs) / len(non_header_secs), 2)
        if non_header_secs
        else 0.0
    )
    coverage_signals = [
        contact_conf > 0,
        bool(skills),
        bool(experience),
        bool(education),
    ]
    overall_conf = round((contact_conf * 0.3) + (section_conf * 0.3) + (sum(coverage_signals) / 4.0) * 0.4, 2)

    return ParsedResume(
        source_filename=doc.filename,
        file_type=doc.file_type,
        raw_text=doc.raw_text,
        normalized_text=normalized_text,
        contact=contact,
        summary=summary_sec.text if summary_sec and summary_sec.text else None,
        total_experience_years=total_years,
        experience=experience,
        education=education,
        skills=skills,
        projects=projects,
        certifications=certifications,
        languages=languages,
        raw_sections=raw_sections,
        entities=entities,
        parsing_warnings=warnings,
        confidence_scores={
            "contact": contact_conf,
            "sections": section_conf,
            "overall": overall_conf,
        },
    )


def parse_resume(
    source: str | Path | bytes,
    filename: str | None = None,
    model_name: str = "en_core_web_sm",
    reference_date: date | None = None,
) -> ParsedResume:
    """Ingest a PDF, DOCX, or TXT resume and parse it into a structured ParsedResume."""
    doc = extract_document(source, filename=filename)
    return parse_extracted_document(doc, model_name=model_name, reference_date=reference_date)


def parse_resume_text(
    text: str,
    filename: str | None = None,
    model_name: str = "en_core_web_sm",
    reference_date: date | None = None,
) -> ParsedResume:
    """Parse raw resume text directly into a structured ParsedResume."""
    normalized = normalize_document_text(text)
    lines = [
        TextLine(text=normalize_line_text(ln), page=1, source="text")
        for ln in text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
        if normalize_line_text(ln)
    ]
    doc = ExtractedDocument(
        filename=filename,
        file_type="txt",
        raw_text=text,
        normalized_text=normalized,
        lines=lines,
        page_count=1,
    )
    return parse_extracted_document(doc, model_name=model_name, reference_date=reference_date)
