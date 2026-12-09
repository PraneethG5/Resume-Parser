"""Work experience segmentation, date normalization, and tenure calculation."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date

from resume_parser.ingestion.base import TextLine
from resume_parser.nlp.ner import load_nlp
from resume_parser.nlp.sectioner import DocumentSection
from resume_parser.nlp.skills import extract_skills_from_text
from resume_parser.schemas import ExperienceItem, SectionType

_MONTH_MAP = {
    "jan": 1, "january": 1,
    "feb": 2, "february": 2,
    "mar": 3, "march": 3,
    "apr": 4, "april": 4,
    "may": 5,
    "jun": 6, "june": 6,
    "jul": 7, "july": 7,
    "aug": 8, "august": 8,
    "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10,
    "nov": 11, "november": 11,
    "dec": 12, "december": 12,
}

_DATE_TOKEN_PAT = (
    r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    r"Jul(?:y)?|Aug(?:ust)?|Sep(?:tember|t)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
    r"[\s.,-]*\d{4}|\d{1,2}/\d{4}|(?:19|20)\d{2}"
)

_DATE_RANGE_RE = re.compile(
    rf"(?P<start>{_DATE_TOKEN_PAT})\s*(?:-|to|–|—)\s*(?P<end>{_DATE_TOKEN_PAT}|Present|Current|Now)\b",
    re.IGNORECASE,
)

_ROLE_KEYWORDS = {
    "engineer", "developer", "scientist", "manager", "architect", "analyst",
    "lead", "director", "consultant", "intern", "specialist", "officer",
    "administrator", "researcher", "designer", "coordinator", "vp", "cto",
    "ceo", "head", "fellow", "associate", "programmer", "devops", "sre",
}

_LOCATION_HINT_RE = re.compile(
    r"\b(?:[A-Z][a-zA-Z.\s]{1,22},\s*(?:[A-Z]{2}|India|UK|USA|Canada|Germany|Remote)|Remote|Hybrid)\b"
)


@dataclass
class ParsedDateRange:
    """Normalized start/end representation for a single date range."""

    raw: str
    start_date: str
    end_date: str
    start_index: int
    end_index: int
    is_current: bool
    duration_months: int


def _parse_single_date(
    token: str,
    is_end: bool,
    reference_date: date,
) -> tuple[str, int, bool]:
    cleaned = token.strip().rstrip(".,")
    lower = cleaned.lower()
    if lower in {"present", "current", "now"}:
        idx = reference_date.year * 12 + reference_date.month - 1
        return "Present", idx, True

    slash_match = re.fullmatch(r"(\d{1,2})/(\d{4})", cleaned)
    if slash_match:
        month = max(1, min(12, int(slash_match.group(1))))
        year = int(slash_match.group(2))
        return f"{year:04d}-{month:02d}", year * 12 + month - 1, False

    month_year_match = re.fullmatch(
        r"([A-Za-z]+)[\s.,-]*(\d{4})", cleaned
    )
    if month_year_match:
        month_name = month_year_match.group(1).lower()
        year = int(month_year_match.group(2))
        month = _MONTH_MAP.get(month_name, 12 if is_end else 1)
        return f"{year:04d}-{month:02d}", year * 12 + month - 1, False

    year_match = re.fullmatch(r"((?:19|20)\d{2})", cleaned)
    if year_match:
        year = int(year_match.group(1))
        month = 12 if is_end else 1
        return f"{year:04d}", year * 12 + month - 1, False

    idx = reference_date.year * 12 + reference_date.month - 1
    return cleaned, idx, False


def parse_date_range(
    text: str,
    reference_date: date | None = None,
) -> ParsedDateRange | None:
    """Find and normalize the first date range in text."""
    match = _DATE_RANGE_RE.search(text)
    if not match:
        return None

    ref = reference_date or date.today()
    start_str, start_idx, _ = _parse_single_date(match.group("start"), is_end=False, reference_date=ref)
    end_str, end_idx, is_current = _parse_single_date(match.group("end"), is_end=True, reference_date=ref)

    if end_idx < start_idx:
        end_idx = start_idx

    duration = max(1, end_idx - start_idx + 1)
    return ParsedDateRange(
        raw=match.group(0).strip(),
        start_date=start_str,
        end_date=end_str,
        start_index=start_idx,
        end_index=end_idx,
        is_current=is_current,
        duration_months=duration,
    )


def _to_month_index(date_str: str, is_end: bool, reference_date: date) -> int | None:
    if not date_str:
        return None
    if date_str.lower() in {"present", "current", "now"}:
        return reference_date.year * 12 + reference_date.month - 1
    ym = re.fullmatch(r"(\d{4})-(\d{2})", date_str)
    if ym:
        return int(ym.group(1)) * 12 + int(ym.group(2)) - 1
    y = re.fullmatch(r"(\d{4})", date_str)
    if y:
        month = 12 if is_end else 1
        return int(y.group(1)) * 12 + month - 1
    return None


def calculate_total_experience_years(
    items: list[ExperienceItem],
    reference_date: date | None = None,
) -> float:
    """Compute net total years of experience by merging overlapping date intervals."""
    ref = reference_date or date.today()
    intervals: list[tuple[int, int]] = []

    for item in items:
        if not item.start_date:
            continue
        start_idx = _to_month_index(item.start_date, is_end=False, reference_date=ref)
        end_token = "Present" if item.is_current else (item.end_date or item.start_date)
        end_idx = _to_month_index(end_token, is_end=True, reference_date=ref)
        if start_idx is None or end_idx is None:
            continue
        if end_idx < start_idx:
            end_idx = start_idx
        intervals.append((start_idx, end_idx))

    if not intervals:
        return 0.0

    intervals.sort()
    merged: list[list[int]] = [[intervals[0][0], intervals[0][1]]]
    for start_idx, end_idx in intervals[1:]:
        if start_idx <= merged[-1][1] + 1:
            merged[-1][1] = max(merged[-1][1], end_idx)
        else:
            merged.append([start_idx, end_idx])

    total_months = sum(end - start + 1 for start, end in merged)
    return round(total_months / 12.0, 2)


def _looks_like_role(text: str) -> bool:
    words = {w.strip(".,()/").lower() for w in text.split()}
    return bool(words & _ROLE_KEYWORDS)


def _extract_header_fields(
    header_lines: list[str],
    date_raw: str,
    model_name: str = "en_core_web_sm",
) -> tuple[str | None, str | None, str | None]:
    joined = " | ".join(ln.strip() for ln in header_lines if ln.strip())
    scrubbed = joined.replace(date_raw, "")
    scrubbed = re.sub(r"\(\s*\)", "", scrubbed)

    location: str | None = None
    loc_match = _LOCATION_HINT_RE.search(scrubbed)
    if loc_match:
        location = loc_match.group(0).strip()
        scrubbed = scrubbed.replace(location, "")

    raw_parts = re.split(r"\s*\|\s*|\s+[-–—@]\s+|\s+at\s+", scrubbed)
    parts: list[str] = []
    for part in raw_parts:
        clean = part.strip(" ,|-–—()")
        if clean:
            parts.append(clean)

    if len(parts) == 1 and "," in parts[0]:
        comma_parts = [p.strip() for p in parts[0].split(",") if p.strip()]
        if len(comma_parts) == 2:
            parts = comma_parts

    title: str | None = None
    company: str | None = None

    if len(parts) == 1:
        if _looks_like_role(parts[0]):
            title = parts[0]
        else:
            company = parts[0]
    elif len(parts) >= 2:
        role_idx = next((idx for idx, p in enumerate(parts) if _looks_like_role(p)), None)
        if role_idx is not None:
            title = parts[role_idx]
            remaining = [p for idx, p in enumerate(parts) if idx != role_idx]
            if remaining:
                company = remaining[0]
        else:
            nlp = load_nlp(model_name)
            org_idx = None
            for idx, p in enumerate(parts):
                doc = nlp(p)
                if any(ent.label_ == "ORG" for ent in doc.ents):
                    org_idx = idx
                    break
            if org_idx is not None:
                company = parts[org_idx]
                remaining = [p for idx, p in enumerate(parts) if idx != org_idx]
                if remaining:
                    title = remaining[0]
            else:
                title = parts[0]
                company = parts[1]

    return title, company, location


def parse_experience(
    section_or_text: DocumentSection | str | None,
    model_name: str = "en_core_web_sm",
    reference_date: date | None = None,
) -> list[ExperienceItem]:
    """Parse an experience section into structured ExperienceItem entries."""
    if section_or_text is None:
        return []

    if isinstance(section_or_text, str):
        lines = [TextLine(text=ln.strip(), source="text") for ln in section_or_text.splitlines() if ln.strip()]
    else:
        lines = [ln for ln in section_or_text.lines if ln.text.strip()]

    if not lines:
        return []

    date_line_indices = [idx for idx, ln in enumerate(lines) if _DATE_RANGE_RE.search(ln.text)]
    if not date_line_indices:
        raw_blob = "\n".join(ln.text for ln in lines)
        bullets = [ln.text[2:].strip() for ln in lines if ln.text.startswith("- ")]
        title, company, location = _extract_header_fields([lines[0].text], "", model_name=model_name)
        skills = [s.canonical_name for s in extract_skills_from_text(raw_blob, section=SectionType.EXPERIENCE)]
        return [
            ExperienceItem(
                title=title,
                company=company,
                location=location,
                bullets=bullets,
                extracted_skills=skills,
                raw_text=raw_blob,
            )
        ]

    entry_starts: list[tuple[int, int]] = []
    for d_idx in date_line_indices:
        start_idx = d_idx
        if d_idx > 0:
            prev_text = lines[d_idx - 1].text.strip()
            already_used = bool(entry_starts and d_idx - 1 <= entry_starts[-1][1])
            if (
                not already_used
                and not prev_text.startswith("- ")
                and len(prev_text) <= 90
                and (lines[d_idx - 1].is_bold or _looks_like_role(prev_text) or len(lines[d_idx].text.strip()) <= 35)
            ):
                start_idx = d_idx - 1
        entry_starts.append((start_idx, d_idx))

    items: list[ExperienceItem] = []
    for pos, (start_idx, date_idx) in enumerate(entry_starts):
        end_idx = entry_starts[pos + 1][0] if pos + 1 < len(entry_starts) else len(lines)
        block_lines = lines[start_idx:end_idx]
        header_lines = [ln.text for ln in lines[start_idx : date_idx + 1]]
        body_lines = lines[date_idx + 1 : end_idx]

        parsed_range = parse_date_range(lines[date_idx].text, reference_date=reference_date)
        date_raw = parsed_range.raw if parsed_range else ""
        title, company, location = _extract_header_fields(
            header_lines, date_raw=date_raw, model_name=model_name
        )

        bullets: list[str] = []
        for ln in body_lines:
            txt = ln.text.strip()
            if txt.startswith("- "):
                bullets.append(txt[2:].strip())
            elif txt:
                bullets.append(txt)

        raw_text = "\n".join(ln.text for ln in block_lines)
        skills = [
            s.canonical_name
            for s in extract_skills_from_text(raw_text, section=SectionType.EXPERIENCE)
        ]

        items.append(
            ExperienceItem(
                title=title,
                company=company,
                location=location,
                start_date=parsed_range.start_date if parsed_range else None,
                end_date=parsed_range.end_date if parsed_range else None,
                is_current=parsed_range.is_current if parsed_range else False,
                duration_months=parsed_range.duration_months if parsed_range else None,
                bullets=bullets,
                extracted_skills=skills,
                raw_text=raw_text,
            )
        )

    return items
