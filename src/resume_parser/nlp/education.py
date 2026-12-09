"""Education, projects, certifications, and spoken language extraction."""

from __future__ import annotations

import re

from resume_parser.ingestion.base import TextLine
from resume_parser.nlp.experience import parse_date_range
from resume_parser.nlp.ner import load_nlp
from resume_parser.nlp.sectioner import DocumentSection
from resume_parser.nlp.skills import extract_skills_from_text
from resume_parser.schemas import EducationItem, ProjectItem, SectionType

_DEGREE_RE = re.compile(
    r"(?<!\w)(?:Ph\.?D\.?|Doctor(?:ate)? of [A-Za-z &]+|"
    r"M\.?S\.?|M\.?Sc\.?|M\.?Tech\.?|M\.?B\.?A\.?|M\.?A\.?|Master(?:'s)?(?: of [A-Za-z &]+)?|"
    r"B\.?S\.?|B\.?Sc\.?|B\.?Tech\.?|B\.?E\.?|B\.?A\.?|Bachelor(?:'s)?(?: of [A-Za-z &]+)?|"
    r"Associate(?:'s)?(?: of [A-Za-z &]+)?)(?!\w)",
    re.IGNORECASE,
)

_GPA_RE = re.compile(
    r"(?:(?:C?GPA|Grade)\s*[:\-]?\s*)(\d\.\d{1,2}(?:\s*/\s*(?:4(?:\.0)?|5(?:\.0)?|10(?:\.0)?))?)"
    r"|(\d\.\d{1,2}\s*/\s*(?:4\.0|4|10\.0|10))",
    re.IGNORECASE,
)

_INSTITUTION_HINT_RE = re.compile(
    r"\b(?:University|Institute|College|School|Academy|Polytechnic|IIT|NIT|MIT|IIIT)\b",
    re.IGNORECASE,
)

_YEAR_RE = re.compile(r"\b((?:19|20)\d{2})\b")
_URL_RE = re.compile(r"https?://[^\s|,;)\]]+", re.IGNORECASE)


def _split_education_blocks(lines: list[TextLine]) -> list[list[TextLine]]:
    blocks: list[list[TextLine]] = []
    current: list[TextLine] = []

    for ln in lines:
        txt = ln.text.strip()
        if not txt:
            continue
        starts_new = bool(
            current
            and (_DEGREE_RE.search(txt) or _INSTITUTION_HINT_RE.search(txt))
            and any(_DEGREE_RE.search(c.text) or _INSTITUTION_HINT_RE.search(c.text) for c in current)
            and any(_DEGREE_RE.search(c.text) for c in current)
            and any(_INSTITUTION_HINT_RE.search(c.text) for c in current)
        )
        if starts_new:
            blocks.append(current)
            current = [ln]
        else:
            current.append(ln)

    if current:
        blocks.append(current)
    return blocks


def _extract_field_of_study(text: str, degree: str | None) -> str | None:
    if not degree:
        return None
    idx = text.find(degree)
    tail = text[idx + len(degree) :] if idx >= 0 else text
    in_match = re.match(r"^\s*(?:in|of)\s+([A-Za-z0-9 &/-]{2,55})", tail, re.IGNORECASE)
    if in_match:
        candidate = re.split(r"[,|\-(]|\b(?:from|at)\b", in_match.group(1))[0].strip()
        return candidate or None

    direct_match = re.match(r"^\s+([A-Z][A-Za-z &/-]{2,45})", tail)
    if direct_match:
        candidate = re.split(r"[,|\-(]|\b(?:from|at)\b", direct_match.group(1))[0].strip()
        if candidate and not _INSTITUTION_HINT_RE.search(candidate):
            return candidate
    return None


def _extract_institution(lines: list[str], model_name: str = "en_core_web_sm") -> str | None:
    for line in lines:
        parts = [p.strip() for p in re.split(r"[|,\u2014]+", line) if p.strip()]
        for part in parts:
            if _INSTITUTION_HINT_RE.search(part):
                cleaned = _YEAR_RE.sub("", part)
                cleaned = re.sub(r"\(\s*-\s*\)|\(\s*\)", "", cleaned).strip(" ,|-()")
                if cleaned:
                    return cleaned

    nlp = load_nlp(model_name)
    doc = nlp("\n".join(lines))
    for ent in doc.ents:
        if ent.label_ == "ORG" and not _DEGREE_RE.search(ent.text):
            return ent.text.strip()
    return None


def parse_education(
    section_or_text: DocumentSection | str | None,
    model_name: str = "en_core_web_sm",
) -> list[EducationItem]:
    """Parse an education section into structured EducationItem entries."""
    if section_or_text is None:
        return []

    if isinstance(section_or_text, str):
        lines = [TextLine(text=ln.strip(), source="text") for ln in section_or_text.splitlines() if ln.strip()]
    else:
        lines = [ln for ln in section_or_text.lines if ln.text.strip()]

    if not lines:
        return []

    items: list[EducationItem] = []
    for block in _split_education_blocks(lines):
        raw_lines = [ln.text.strip() for ln in block]
        raw_text = "\n".join(raw_lines)

        degree_match = _DEGREE_RE.search(raw_text)
        degree = degree_match.group(0).strip() if degree_match else None
        field = _extract_field_of_study(raw_text, degree)

        gpa_match = _GPA_RE.search(raw_text)
        gpa = (gpa_match.group(1) or gpa_match.group(2)).replace(" ", "") if gpa_match else None

        date_range = parse_date_range(raw_text)
        if date_range:
            start_date = date_range.start_date
            end_date = date_range.end_date
        else:
            years = _YEAR_RE.findall(raw_text)
            start_date = None
            end_date = years[-1] if years else None

        institution = _extract_institution(raw_lines, model_name=model_name)

        items.append(
            EducationItem(
                institution=institution,
                degree=degree,
                field_of_study=field,
                start_date=start_date,
                end_date=end_date,
                gpa=gpa,
                raw_text=raw_text,
            )
        )

    return items


def parse_projects(section_or_text: DocumentSection | str | None) -> list[ProjectItem]:
    """Parse a projects section into ProjectItem records."""
    if section_or_text is None:
        return []

    if isinstance(section_or_text, str):
        lines = [ln.strip() for ln in section_or_text.splitlines() if ln.strip()]
    else:
        lines = [ln.text.strip() for ln in section_or_text.lines if ln.text.strip()]

    if not lines:
        return []

    entries: list[list[str]] = []
    for ln in lines:
        if not ln.startswith("- ") and (not entries or any(item.startswith("- ") for item in entries[-1])):
            entries.append([ln])
        elif not ln.startswith("- ") and len(ln) <= 75 and "|" in ln:
            entries.append([ln])
        else:
            if not entries:
                entries.append([ln])
            else:
                entries[-1].append(ln)

    projects: list[ProjectItem] = []
    for block in entries:
        header = block[0].lstrip("- ").strip()
        url_match = _URL_RE.search("\n".join(block))
        url = url_match.group(0).rstrip(".,;)") if url_match else None

        name = re.split(r"\s*[|\u2014]\s*|\s+-\s+", header)[0].strip()
        desc_parts = [header] + [ln.lstrip("- ").strip() for ln in block[1:]]
        description = " ".join(part for part in desc_parts if part)
        techs = [
            s.canonical_name
            for s in extract_skills_from_text("\n".join(block), section=SectionType.PROJECTS)
        ]

        projects.append(
            ProjectItem(
                name=name or None,
                description=description,
                technologies=techs,
                url=url,
            )
        )
    return projects


def parse_certifications(section_or_text: DocumentSection | str | None) -> list[str]:
    """Extract cleaned certification lines."""
    if section_or_text is None:
        return []
    text = section_or_text if isinstance(section_or_text, str) else section_or_text.text
    certs = [ln.lstrip("- ").strip() for ln in text.splitlines() if ln.strip()]
    return list(dict.fromkeys(certs))


def parse_languages(section_or_text: DocumentSection | str | None) -> list[str]:
    """Extract spoken languages from a languages section."""
    if section_or_text is None:
        return []
    text = section_or_text if isinstance(section_or_text, str) else section_or_text.text
    tokens = [
        tok.lstrip("- ").strip()
        for tok in re.split(r"[,|\n;/]+", text)
        if tok.strip()
    ]
    return list(dict.fromkeys(tokens))
