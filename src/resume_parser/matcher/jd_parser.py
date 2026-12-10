"""Job Description parser extracting skill requirements, seniority, and key phrases."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from resume_parser.nlp.ner import load_nlp
from resume_parser.nlp.skills import extract_skills_from_text
from resume_parser.schemas import SectionType

_YEARS_RE = re.compile(
    r"(?:at\s+least|minimum(?:\s+of)?|min\.?)?\s*(\d{1,2})(?:\s*(?:-|to)\s*\d{1,2})?\+?\s*"
    r"(?:years?|yrs?)(?:\s+of)?(?:\s+[A-Za-z]+){0,3}\s*(?:experience|exp)?",
    re.IGNORECASE,
)

_PREFERRED_HEADER_RE = re.compile(
    r"^\s*(?:preferred|nice\s+to\s+have|bonus|desired|plus|optional)\b",
    re.IGNORECASE,
)
_REQUIRED_HEADER_RE = re.compile(
    r"^\s*(?:required|requirements|qualifications|must\s+have|minimum\s+qualifications|what\s+you\s+bring)\b",
    re.IGNORECASE,
)


@dataclass
class ParsedJobDescription:
    """Structured representation of a target job description."""

    raw_text: str
    required_skills: list[str] = field(default_factory=list)
    preferred_skills: list[str] = field(default_factory=list)
    all_skills: list[str] = field(default_factory=list)
    required_years: float | None = None
    key_phrases: list[str] = field(default_factory=list)


def _extract_required_years(jd_text: str) -> float | None:
    years_found: list[float] = []
    for match in _YEARS_RE.finditer(jd_text):
        val = int(match.group(1))
        if 0 < val <= 25:
            years_found.append(float(val))
    return max(years_found) if years_found else None


def _extract_key_phrases(jd_text: str, limit: int = 12) -> list[str]:
    nlp = load_nlp()
    doc = nlp(jd_text)
    phrases: list[str] = []
    seen: set[str] = set()

    if doc.has_annotation("DEP"):
        for chunk in doc.noun_chunks:
            clean = chunk.text.strip(" .,:;-•()")
            words = clean.split()
            if not (2 <= len(words) <= 4):
                continue
            key = clean.lower()
            if key not in seen and not any(tok.is_stop for tok in chunk[:1]):
                seen.add(key)
                phrases.append(clean)
                if len(phrases) >= limit:
                    break
    return phrases


def parse_job_description(jd_text: str) -> ParsedJobDescription:
    """Parse raw job description text into required/preferred skills and experience."""
    if not jd_text.strip():
        return ParsedJobDescription(raw_text=jd_text)

    required_lines: list[str] = []
    preferred_lines: list[str] = []
    in_preferred = False

    for raw_line in jd_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if _PREFERRED_HEADER_RE.match(line):
            in_preferred = True
        elif _REQUIRED_HEADER_RE.match(line):
            in_preferred = False

        if in_preferred or re.search(r"\((?:preferred|nice to have|bonus|optional)\)", line, re.IGNORECASE):
            preferred_lines.append(line)
        else:
            required_lines.append(line)

    req_matches = extract_skills_from_text("\n".join(required_lines), section=SectionType.SKILLS)
    pref_matches = extract_skills_from_text("\n".join(preferred_lines), section=SectionType.SKILLS)

    required_skills = [m.canonical_name for m in req_matches]
    required_set = set(required_skills)
    preferred_skills = [m.canonical_name for m in pref_matches if m.canonical_name not in required_set]
    all_skills = list(dict.fromkeys([*required_skills, *preferred_skills]))

    return ParsedJobDescription(
        raw_text=jd_text,
        required_skills=required_skills,
        preferred_skills=preferred_skills,
        all_skills=all_skills,
        required_years=_extract_required_years(jd_text),
        key_phrases=_extract_key_phrases(jd_text),
    )
