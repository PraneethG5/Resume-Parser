"""NLP modules for section segmentation, entity recognition, and structured extraction."""

from resume_parser.nlp.contact import extract_contact
from resume_parser.nlp.education import (
    parse_certifications,
    parse_education,
    parse_languages,
    parse_projects,
)
from resume_parser.nlp.experience import (
    calculate_total_experience_years,
    parse_date_range,
    parse_experience,
)
from resume_parser.nlp.ner import extract_entities, load_nlp
from resume_parser.nlp.pipeline import (
    parse_extracted_document,
    parse_resume,
    parse_resume_text,
)
from resume_parser.nlp.sectioner import (
    DocumentSection,
    classify_heading,
    sections_to_dict,
    segment_sections,
)
from resume_parser.nlp.skills import (
    extract_skills,
    extract_skills_from_text,
    load_skills_taxonomy,
)

__all__ = [
    "DocumentSection",
    "calculate_total_experience_years",
    "classify_heading",
    "extract_contact",
    "extract_entities",
    "extract_skills",
    "extract_skills_from_text",
    "load_nlp",
    "load_skills_taxonomy",
    "parse_certifications",
    "parse_date_range",
    "parse_education",
    "parse_experience",
    "parse_extracted_document",
    "parse_languages",
    "parse_projects",
    "parse_resume",
    "parse_resume_text",
    "sections_to_dict",
    "segment_sections",
]
