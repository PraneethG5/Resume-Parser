"""Contact information, candidate name, location, and profile link extraction."""

from __future__ import annotations

import re

import phonenumbers

from resume_parser.nlp.ner import load_nlp
from resume_parser.nlp.sectioner import DocumentSection
from resume_parser.schemas import ContactInfo, SectionType

_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_LINKEDIN_RE = re.compile(
    r"(?:https?://)?(?:www\.)?linkedin\.com/in/[A-Za-z0-9_.-]+/?",
    re.IGNORECASE,
)
_GITHUB_RE = re.compile(
    r"(?:https?://)?(?:www\.)?github\.com/[A-Za-z0-9_.-]+/?",
    re.IGNORECASE,
)
_URL_RE = re.compile(
    r"(?:https?://|www\.)[A-Za-z0-9.-]+\.[A-Za-z]{2,}(?:/[^\s|,;)\]]*)?",
    re.IGNORECASE,
)
_FALLBACK_PHONE_RE = re.compile(
    r"(?<!\d)(?:\+?\d{1,3}[\s.-]?)?(?:\(\d{2,4}\)|\d{2,4})[\s.-]?\d{3,4}[\s.-]?\d{3,4}(?!\d)"
)
_CITY_STATE_RE = re.compile(
    r"\b([A-Z][a-zA-Z.\s]{1,25},\s*(?:[A-Z]{2}|[A-Z][a-zA-Z\s]{2,20}))\b"
)

_NON_NAME_HINTS = {
    "resume",
    "curriculum",
    "vitae",
    "cv",
    "summary",
    "experience",
    "education",
    "skills",
    "profile",
    "engineer",
    "developer",
    "scientist",
    "analyst",
    "manager",
    "architect",
    "consultant",
    "director",
    "intern",
}


def _normalize_url(url: str) -> str:
    cleaned = url.strip().rstrip(".,;)")
    if not cleaned.lower().startswith(("http://", "https://")):
        return f"https://{cleaned}"
    return cleaned


def _extract_phone(text: str) -> str | None:
    for region in ("US", "IN", "GB", None):
        try:
            for match in phonenumbers.PhoneNumberMatcher(text, region):
                if phonenumbers.is_possible_number(match.number):
                    return phonenumbers.format_number(
                        match.number, phonenumbers.PhoneNumberFormat.INTERNATIONAL
                    )
        except phonenumbers.NumberParseException:
            continue

    for match in _FALLBACK_PHONE_RE.finditer(text):
        candidate = match.group(0).strip()
        digits = re.sub(r"\D", "", candidate)
        if 8 <= len(digits) <= 15 and not re.match(r"^(19|20)\d{2}.*(19|20)\d{2}$", digits):
            return candidate
    return None


def _clean_name_candidate(line: str) -> str:
    return line.title() if line.isupper() else line


def _is_plausible_name_line(line: str) -> bool:
    stripped = line.strip()
    if not stripped or len(stripped) > 45:
        return False
    if any(ch in stripped for ch in ("@", "|", "/", "\\", ":", ";", "•", "- ")):
        return False
    if any(ch.isdigit() for ch in stripped):
        return False
    words = stripped.replace(".", "").split()
    if not (2 <= len(words) <= 4):
        return False
    if any(w.lower() in _NON_NAME_HINTS for w in words):
        return False
    return all(re.match(r"^[A-Za-z][A-Za-z'-]*$", w) for w in words)


def _extract_name(header_lines: list[str], model_name: str = "en_core_web_sm") -> str | None:
    for line in header_lines[:5]:
        if _is_plausible_name_line(line):
            return _clean_name_candidate(line.strip())

    nlp = load_nlp(model_name)
    header_blob = "\n".join(header_lines[:8])
    doc = nlp(header_blob)
    for ent in doc.ents:
        if ent.label_ == "PERSON":
            candidate = ent.text.strip().splitlines()[0]
            if _is_plausible_name_line(candidate):
                return _clean_name_candidate(candidate)
    return None


def _extract_location(header_lines: list[str], model_name: str = "en_core_web_sm") -> str | None:
    for line in header_lines[:8]:
        scrubbed = _EMAIL_RE.sub("", line)
        scrubbed = _URL_RE.sub("", scrubbed)
        match = _CITY_STATE_RE.search(scrubbed)
        if match:
            return match.group(1).strip()

    nlp = load_nlp(model_name)
    for line in header_lines[:8]:
        scrubbed = _EMAIL_RE.sub("", line)
        scrubbed = _URL_RE.sub("", scrubbed)
        doc = nlp(scrubbed)
        gpes = [ent.text.strip() for ent in doc.ents if ent.label_ in {"GPE", "LOC"}]
        if gpes:
            return ", ".join(dict.fromkeys(gpes[:2]))
    return None


def extract_contact(
    text: str,
    sections: list[DocumentSection] | None = None,
    model_name: str = "en_core_web_sm",
) -> ContactInfo:
    """Extract contact details, profile URLs, candidate name, and location."""
    header_lines: list[str] = []
    if sections:
        for sec in sections:
            if sec.section_type == SectionType.HEADER:
                header_lines.extend(ln.text for ln in sec.lines if ln.text.strip())
    if not header_lines:
        header_lines = [ln.strip() for ln in text.splitlines() if ln.strip()][:12]

    header_text = "\n".join(header_lines)
    search_scope = header_text if header_text else text

    email_match = _EMAIL_RE.search(search_scope) or _EMAIL_RE.search(text)
    email = email_match.group(0) if email_match else None

    phone = _extract_phone(search_scope) or _extract_phone(text)

    linkedin_match = _LINKEDIN_RE.search(text)
    linkedin = _normalize_url(linkedin_match.group(0)) if linkedin_match else None

    github_match = _GITHUB_RE.search(text)
    github = _normalize_url(github_match.group(0)) if github_match else None

    portfolio: str | None = None
    other_links: list[str] = []
    seen_urls = {u.lower() for u in (linkedin, github) if u}
    for url_match in _URL_RE.finditer(text):
        raw_url = url_match.group(0)
        if "@" in raw_url:
            continue
        norm = _normalize_url(raw_url)
        key = norm.lower().rstrip("/")
        if any(key == existing.rstrip("/") for existing in seen_urls):
            continue
        if "linkedin.com" in key or "github.com" in key:
            continue
        seen_urls.add(key)
        if portfolio is None:
            portfolio = norm
        else:
            other_links.append(norm)

    full_name = _extract_name(header_lines, model_name=model_name)
    location = _extract_location(header_lines, model_name=model_name)

    return ContactInfo(
        full_name=full_name,
        email=email,
        phone=phone,
        location=location,
        linkedin=linkedin,
        github=github,
        portfolio=portfolio,
        other_links=other_links,
    )
