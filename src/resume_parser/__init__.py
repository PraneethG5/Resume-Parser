"""Hybrid NLP Resume Parser package."""

from resume_parser.matcher import match_resume_to_jd, score_resume_against_jd
from resume_parser.nlp.pipeline import parse_resume, parse_resume_text
from resume_parser.schemas import MatchResult, ParsedResume

__version__ = "0.1.0"

__all__ = [
    "MatchResult",
    "ParsedResume",
    "__version__",
    "match_resume_to_jd",
    "parse_resume",
    "parse_resume_text",
    "score_resume_against_jd",
]
