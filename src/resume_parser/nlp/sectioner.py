"""Hybrid resume section segmentation using heading taxonomy and layout cues."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from statistics import median

from rapidfuzz import fuzz

from resume_parser.ingestion.base import ExtractedDocument, TextLine
from resume_parser.ingestion.normalizer import normalize_line_text
from resume_parser.schemas import SectionType

_HEADING_SYNONYMS: dict[SectionType, tuple[str, ...]] = {
    SectionType.SUMMARY: (
        "summary",
        "professional summary",
        "executive summary",
        "career summary",
        "profile",
        "professional profile",
        "about",
        "about me",
        "objective",
        "career objective",
        "overview",
    ),
    SectionType.EXPERIENCE: (
        "experience",
        "work experience",
        "professional experience",
        "employment",
        "employment history",
        "work history",
        "career history",
        "relevant experience",
        "industry experience",
        "internships",
        "internship experience",
    ),
    SectionType.EDUCATION: (
        "education",
        "academic background",
        "educational background",
        "academic qualifications",
        "qualifications",
        "education and training",
    ),
    SectionType.SKILLS: (
        "skills",
        "technical skills",
        "core competencies",
        "competencies",
        "key skills",
        "technologies",
        "tech stack",
        "tools and technologies",
        "programming languages",
        "areas of expertise",
        "expertise",
        "skills and tools",
    ),
    SectionType.PROJECTS: (
        "projects",
        "personal projects",
        "key projects",
        "selected projects",
        "academic projects",
        "open source",
        "open source projects",
    ),
    SectionType.CERTIFICATIONS: (
        "certifications",
        "certificates",
        "licenses and certifications",
        "licenses & certifications",
        "professional certifications",
        "credentials",
    ),
    SectionType.AWARDS: (
        "awards",
        "honors",
        "honors and awards",
        "honors & awards",
        "achievements",
        "honors and achievements",
    ),
    SectionType.PUBLICATIONS: (
        "publications",
        "research",
        "research publications",
        "papers",
        "patents",
    ),
    SectionType.LANGUAGES: (
        "languages",
        "spoken languages",
    ),
}

_DATE_HINT_RE = re.compile(r"\b(19|20)\d{2}\b|\b(present|current)\b", re.IGNORECASE)
_CLEAN_HEADING_RE = re.compile(r"^[\s:\-|\u2014_•]+|[\s:\-|\u2014_]+$")


@dataclass
class DocumentSection:
    """A contiguous resume block assigned to a canonical section type."""

    section_type: SectionType
    heading: str | None = None
    lines: list[TextLine] = field(default_factory=list)
    confidence: float = 1.0

    @property
    def text(self) -> str:
        return "\n".join(line.text for line in self.lines if line.text)


def _canonicalize_heading_candidate(text: str) -> str:
    cleaned = _CLEAN_HEADING_RE.sub("", text.strip())
    cleaned = cleaned.replace("&", "and")
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned.lower()


def _median_font_size(lines: list[TextLine]) -> float | None:
    sizes = [ln.font_size for ln in lines if ln.font_size and ln.font_size > 0]
    return float(median(sizes)) if sizes else None


def classify_heading(
    line: TextLine,
    median_size: float | None = None,
) -> tuple[SectionType, float] | None:
    """Return (SectionType, confidence) if the line looks like a section heading."""
    raw = line.text.strip()
    if not raw or raw.startswith("- "):
        return None
    if len(raw) > 55 or "@" in raw or "http" in raw.lower() or "www." in raw.lower():
        return None
    if _DATE_HINT_RE.search(raw):
        return None

    candidate = _canonicalize_heading_candidate(raw)
    if not candidate or len(candidate.split()) > 6:
        return None

    best_type: SectionType | None = None
    best_score = 0.0

    for sec_type, aliases in _HEADING_SYNONYMS.items():
        if candidate in aliases:
            best_type = sec_type
            best_score = 0.90
            break
        for alias in aliases:
            ratio = fuzz.ratio(candidate, alias)
            if ratio >= 86:
                score = 0.74 + (ratio - 86) * 0.008
                if score > best_score:
                    best_score = score
                    best_type = sec_type

    if best_type is None:
        return None

    alpha_chars = [ch for ch in raw if ch.isalpha()]
    is_all_caps = len(alpha_chars) >= 3 and all(ch.isupper() for ch in alpha_chars)
    has_trailing_colon = raw.endswith(":")
    is_larger_font = bool(
        median_size and line.font_size and line.font_size >= median_size * 1.08
    )

    if line.is_bold:
        best_score += 0.05
    if is_larger_font:
        best_score += 0.05
    if is_all_caps:
        best_score += 0.04
    if has_trailing_colon:
        best_score += 0.04

    confidence = min(1.0, round(best_score, 3))
    if confidence < 0.82:
        return None
    return best_type, confidence


def segment_sections(doc: ExtractedDocument | str) -> list[DocumentSection]:
    """Segment an ExtractedDocument or plain text into labeled resume sections."""
    if isinstance(doc, str):
        lines = [
            TextLine(text=normalize_line_text(ln), page=1, source="text")
            for ln in doc.replace("\r\n", "\n").replace("\r", "\n").split("\n")
            if normalize_line_text(ln)
        ]
    else:
        lines = [ln for ln in doc.lines if ln.text.strip()]

    if not lines:
        return []

    median_size = _median_font_size(lines)
    sections: list[DocumentSection] = []
    current = DocumentSection(section_type=SectionType.HEADER, heading=None, confidence=0.95)

    for line in lines:
        classified = classify_heading(line, median_size=median_size)
        if classified is not None:
            sec_type, conf = classified
            if current.lines or current.heading is not None:
                sections.append(current)
            current = DocumentSection(
                section_type=sec_type,
                heading=line.text.strip(),
                confidence=conf,
            )
        else:
            current.lines.append(line)

    if current.lines or current.heading is not None:
        sections.append(current)

    return sections


def sections_to_dict(sections: list[DocumentSection]) -> dict[str, str]:
    """Merge segmented sections into a section_name -> text mapping."""
    merged: dict[str, str] = {}
    for sec in sections:
        key = sec.section_type.value
        txt = sec.text.strip()
        if not txt:
            continue
        if key in merged:
            merged[key] = f"{merged[key]}\n\n{txt}"
        else:
            merged[key] = txt
    return merged
