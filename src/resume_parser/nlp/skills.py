"""Curated skill taxonomy matching, alias normalization, and fuzzy fallback."""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

from rapidfuzz import fuzz

from resume_parser.nlp.sectioner import DocumentSection
from resume_parser.schemas import SectionType, SkillMatch

_TAXONOMY_PATH = Path(__file__).resolve().parent.parent / "data" / "skills_taxonomy.json"

_CASE_SENSITIVE_CANONICAL = {"C", "R", "Go"}
_SHORT_ALIAS_BLOCKLIST = {"py", "tf", "js", "ts", "cv"}
_SKILL_SPLIT_RE = re.compile(r"[,|;/•\n]+|\band\b", re.IGNORECASE)


@lru_cache(maxsize=1)
def load_skills_taxonomy(path: Path = _TAXONOMY_PATH) -> dict[str, dict[str, list[str]]]:
    """Load the categorized canonical skills -> aliases taxonomy."""
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _compile_alias_pattern(alias: str, case_sensitive: bool = False) -> re.Pattern[str]:
    escaped = re.escape(alias)
    pattern = rf"(?<![A-Za-z0-9_+#.]){escaped}(?![A-Za-z0-9_+#])"
    flags = 0 if case_sensitive else re.IGNORECASE
    return re.compile(pattern, flags)


@lru_cache(maxsize=1)
def _compiled_skill_index() -> list[tuple[str, str, str, re.Pattern[str]]]:
    taxonomy = load_skills_taxonomy()
    index: list[tuple[str, str, str, re.Pattern[str]]] = []

    for category, skills in taxonomy.items():
        for canonical, aliases in skills.items():
            candidates = list(dict.fromkeys([canonical, *aliases]))
            for alias in candidates:
                is_case_sensitive = alias in _CASE_SENSITIVE_CANONICAL or (
                    len(alias) <= 2 and alias.isupper()
                )
                index.append(
                    (
                        canonical,
                        category,
                        alias,
                        _compile_alias_pattern(alias, case_sensitive=is_case_sensitive),
                    )
                )

    index.sort(key=lambda item: len(item[2]), reverse=True)
    return index


def _match_short_ambiguous_skills(text: str, section: SectionType) -> list[SkillMatch]:
    matches: list[SkillMatch] = []
    taxonomy = load_skills_taxonomy()
    for canonical in _CASE_SENSITIVE_CANONICAL:
        pattern = re.compile(rf"(?<![A-Za-z0-9_+#.]){re.escape(canonical)}(?![A-Za-z0-9_+#.])")
        for m in pattern.finditer(text):
            if canonical == "C" and m.end() < len(text) and text[m.end() : m.end() + 2] in {"++", "#"}:
                continue
            if canonical in {"C", "R"} and section != SectionType.SKILLS:
                window = text[max(0, m.start() - 12) : min(len(text), m.end() + 12)]
                if not re.search(r"[,/|]", window):
                    continue
            category = next(
                (cat for cat, items in taxonomy.items() if canonical in items),
                "Programming Languages",
            )
            matches.append(
                SkillMatch(
                    canonical_name=canonical,
                    category=category,
                    matched_alias=m.group(0),
                    confidence=0.95 if section == SectionType.SKILLS else 0.85,
                    source_section=section,
                )
            )
            break
    return matches


def extract_skills_from_text(
    text: str,
    section: SectionType = SectionType.OTHER,
    enable_fuzzy: bool = False,
) -> list[SkillMatch]:
    """Extract normalized skills from a single text block."""
    if not text.strip():
        return []

    found: dict[str, SkillMatch] = {}

    for canonical, category, alias, pattern in _compiled_skill_index():
        if canonical in found:
            continue
        if canonical in _CASE_SENSITIVE_CANONICAL and alias == canonical:
            continue
        if alias.lower() in _SHORT_ALIAS_BLOCKLIST and section != SectionType.SKILLS:
            continue

        match = pattern.search(text)
        if match:
            found[canonical] = SkillMatch(
                canonical_name=canonical,
                category=category,
                matched_alias=match.group(0),
                confidence=1.0,
                source_section=section,
            )

    for short_match in _match_short_ambiguous_skills(text, section):
        found.setdefault(short_match.canonical_name, short_match)

    if enable_fuzzy and section == SectionType.SKILLS:
        taxonomy = load_skills_taxonomy()
        alias_lookup: list[tuple[str, str, str]] = []
        for cat, items in taxonomy.items():
            for canon, aliases in items.items():
                if canon in found:
                    continue
                for alias in [canon, *aliases]:
                    if len(alias) >= 4:
                        alias_lookup.append((canon, cat, alias))

        for raw_token in _SKILL_SPLIT_RE.split(text):
            token = raw_token.strip(" .:-()[]{}")
            if len(token) < 4 or len(token) > 35:
                continue
            token_lower = token.lower()
            best_score = 0.0
            best_hit: tuple[str, str, str] | None = None
            for canon, cat, alias in alias_lookup:
                if canon in found:
                    continue
                score = fuzz.ratio(token_lower, alias.lower())
                if score >= 88 and score > best_score:
                    best_score = score
                    best_hit = (canon, cat, alias)
            if best_hit:
                canon, cat, _ = best_hit
                found[canon] = SkillMatch(
                    canonical_name=canon,
                    category=cat,
                    matched_alias=token,
                    confidence=round(best_score / 100.0, 2),
                    source_section=section,
                )

    return sorted(found.values(), key=lambda s: (s.category, s.canonical_name.lower()))


def extract_skills(
    text: str,
    sections: list[DocumentSection] | None = None,
) -> list[SkillMatch]:
    """Extract and deduplicate normalized skills across resume sections."""
    merged: dict[str, SkillMatch] = {}
    priority = {
        SectionType.SKILLS: 3,
        SectionType.EXPERIENCE: 2,
        SectionType.PROJECTS: 2,
        SectionType.SUMMARY: 1,
        SectionType.EDUCATION: 1,
        SectionType.CERTIFICATIONS: 1,
    }

    if sections:
        ordered_sections = sorted(
            sections,
            key=lambda s: priority.get(s.section_type, 0),
            reverse=True,
        )
        for sec in ordered_sections:
            sec_matches = extract_skills_from_text(
                sec.text,
                section=sec.section_type,
                enable_fuzzy=(sec.section_type == SectionType.SKILLS),
            )
            for item in sec_matches:
                existing = merged.get(item.canonical_name)
                if existing is None:
                    merged[item.canonical_name] = item
                else:
                    existing_pri = priority.get(existing.source_section, 0)
                    new_pri = priority.get(item.source_section, 0)
                    if new_pri > existing_pri or (
                        new_pri == existing_pri and item.confidence > existing.confidence
                    ):
                        merged[item.canonical_name] = item
    else:
        for item in extract_skills_from_text(text, section=SectionType.OTHER):
            merged[item.canonical_name] = item

    return sorted(merged.values(), key=lambda s: (s.category, s.canonical_name.lower()))
