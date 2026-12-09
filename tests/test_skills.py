"""Tests for skill taxonomy matching, alias normalization, and boundary safety."""

from __future__ import annotations

from resume_parser.ingestion.base import TextLine
from resume_parser.nlp.sectioner import DocumentSection
from resume_parser.nlp.skills import extract_skills, extract_skills_from_text
from resume_parser.schemas import SectionType


def test_skill_alias_normalization() -> None:
    text = "Proficient in k8s, postgres, sklearn, tf, js, and ci/cd pipelines."
    matches = extract_skills_from_text(text, section=SectionType.SKILLS)
    names = {m.canonical_name for m in matches}

    assert {"Kubernetes", "PostgreSQL", "scikit-learn", "TensorFlow", "JavaScript", "CI/CD"} <= names


def test_short_and_punctuation_skills_avoid_false_positives() -> None:
    prose = "I want to go to Seattle and study computer science (C.S.) with strong teamwork."
    matches = extract_skills_from_text(prose, section=SectionType.EXPERIENCE)
    names = {m.canonical_name for m in matches}

    assert "Go" not in names
    assert "C" not in names
    assert "R" not in names

    skills_line = "Languages: C, C++, C#, Go, R, Python, .NET"
    skill_matches = extract_skills_from_text(skills_line, section=SectionType.SKILLS)
    skill_names = {m.canonical_name for m in skill_matches}
    assert {"C", "C++", "C#", "Go", "R", "Python", ".NET"} <= skill_names


def test_fuzzy_skill_matching_in_skills_section() -> None:
    text = "Kuberntes, Postgress, FastAPI"
    matches = extract_skills_from_text(text, section=SectionType.SKILLS, enable_fuzzy=True)
    by_name = {m.canonical_name: m for m in matches}

    assert "Kubernetes" in by_name
    assert by_name["Kubernetes"].confidence < 1.0
    assert "PostgreSQL" in by_name
    assert by_name["FastAPI"].confidence == 1.0


def test_extract_skills_prioritizes_skills_section() -> None:
    sections = [
        DocumentSection(
            section_type=SectionType.EXPERIENCE,
            lines=[TextLine(text="Used Python and Docker in production.")],
        ),
        DocumentSection(
            section_type=SectionType.SKILLS,
            lines=[TextLine(text="Python, Docker, FastAPI")],
        ),
    ]
    merged = extract_skills("", sections=sections)
    by_name = {m.canonical_name: m for m in merged}
    assert by_name["Python"].source_section == SectionType.SKILLS
    assert by_name["FastAPI"].source_section == SectionType.SKILLS
