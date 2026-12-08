"""Custom spaCy NER pipeline and EntityRuler for resume entities."""

from __future__ import annotations

import re
from functools import lru_cache

import spacy
from spacy.language import Language

from resume_parser.schemas import EntitySpan

_DEGREE_PATTERNS = [
    {"label": "DEGREE", "pattern": [{"LOWER": {"IN": ["b.s.", "b.s", "bs", "b.sc.", "b.sc", "bsc", "b.tech", "btech", "b.e.", "be", "b.a.", "ba"]}}]},
    {"label": "DEGREE", "pattern": [{"LOWER": {"IN": ["m.s.", "m.s", "ms", "m.sc.", "m.sc", "msc", "m.tech", "mtech", "m.b.a.", "mba", "m.a.", "ma", "ph.d.", "ph.d", "phd"]}}]},
    {"label": "DEGREE", "pattern": [{"LOWER": {"IN": ["bachelor", "bachelors", "master", "masters", "associate", "doctor"]}}, {"LOWER": "of"}, {"IS_ALPHA": True, "OP": "+"}]},
    {"label": "DEGREE", "pattern": [{"LOWER": {"IN": ["bachelor's", "master's"]}}, {"LOWER": "degree", "OP": "?"}]},
]

_CERT_PATTERNS = [
    {"label": "CERTIFICATION", "pattern": [{"TEXT": "AWS"}, {"LOWER": "certified"}, {"IS_ALPHA": True, "OP": "+"}]},
    {"label": "CERTIFICATION", "pattern": [{"TEXT": "AWS"}, {"LOWER": "solutions"}, {"LOWER": "architect"}]},
    {"label": "CERTIFICATION", "pattern": [{"LOWER": "google"}, {"LOWER": "cloud"}, {"LOWER": "certified"}, {"IS_ALPHA": True, "OP": "*"}]},
    {"label": "CERTIFICATION", "pattern": [{"LOWER": "microsoft"}, {"LOWER": "certified"}, {"IS_ALPHA": True, "OP": "+"}]},
    {"label": "CERTIFICATION", "pattern": [{"TEXT": {"IN": ["CKA", "CKAD", "PMP", "CISSP", "CSM", "CFA"]}}]},
]

_DATE_RANGE_RE = re.compile(
    r"\b(?:(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    r"Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
    r"[\s.,-]*\d{4}|\d{1,2}/\d{4}|(?:19|20)\d{2})\s*(?:-|to|–|—)\s*"
    r"(?:(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    r"Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
    r"[\s.,-]*\d{4}|\d{1,2}/\d{4}|(?:19|20)\d{2}|Present|Current|Now)\b",
    re.IGNORECASE,
)

_RELEVANT_LABELS = {"PERSON", "ORG", "GPE", "LOC", "DATE", "DEGREE", "CERTIFICATION"}


@lru_cache(maxsize=2)
def load_nlp(model_name: str = "en_core_web_sm") -> Language:
    """Load and cache the spaCy pipeline with resume-specific EntityRuler patterns."""
    try:
        nlp = spacy.load(model_name)
    except OSError:
        nlp = spacy.blank("en")

    if "entity_ruler" not in nlp.pipe_names:
        if "ner" in nlp.pipe_names:
            ruler = nlp.add_pipe("entity_ruler", before="ner")
        else:
            ruler = nlp.add_pipe("entity_ruler")
        ruler.add_patterns(_DEGREE_PATTERNS + _CERT_PATTERNS)

    return nlp


def extract_entities(text: str, model_name: str = "en_core_web_sm") -> list[EntitySpan]:
    """Run spaCy NER + custom EntityRuler and date-range matching on resume text."""
    if not text.strip():
        return []

    nlp = load_nlp(model_name)
    doc = nlp(text)
    spans: list[EntitySpan] = []
    occupied: list[tuple[int, int]] = []

    for match in _DATE_RANGE_RE.finditer(text):
        start, end = match.start(), match.end()
        spans.append(
            EntitySpan(
                text=match.group(0).strip(),
                label="DATE_RANGE",
                start_char=start,
                end_char=end,
                source="regex",
            )
        )
        occupied.append((start, end))

    for ent in doc.ents:
        if ent.label_ not in _RELEVANT_LABELS:
            continue
        overlaps_range = any(
            not (ent.end_char <= o_start or ent.start_char >= o_end)
            for o_start, o_end in occupied
        )
        if overlaps_range and ent.label_ == "DATE":
            continue
        source = "entity_ruler" if ent.ent_id_ or ent.label_ in {"DEGREE", "CERTIFICATION"} else "spacy_ner"
        spans.append(
            EntitySpan(
                text=ent.text.strip(),
                label=ent.label_,
                start_char=ent.start_char,
                end_char=ent.end_char,
                source=source,
            )
        )

    spans.sort(key=lambda s: (s.start_char, s.end_char))
    return spans
