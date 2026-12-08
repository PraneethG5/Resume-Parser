"""NLP modules for section segmentation, contact extraction, and named entity recognition."""

from resume_parser.nlp.contact import extract_contact
from resume_parser.nlp.ner import extract_entities, load_nlp
from resume_parser.nlp.sectioner import (
    DocumentSection,
    classify_heading,
    sections_to_dict,
    segment_sections,
)

__all__ = [
    "DocumentSection",
    "classify_heading",
    "extract_contact",
    "extract_entities",
    "load_nlp",
    "sections_to_dict",
    "segment_sections",
]
