"""Tests for experience, overlapping-date calculation, education, and projects parsing."""

from __future__ import annotations

from datetime import date

from resume_parser.nlp.education import (
    parse_certifications,
    parse_education,
    parse_languages,
    parse_projects,
)
from resume_parser.nlp.experience import calculate_total_experience_years, parse_experience
from resume_parser.schemas import ExperienceItem


def test_parse_experience_single_and_multiline_headers() -> None:
    exp_text = (
        "Senior NLP Engineer | NovaTech | San Francisco, CA | Jan 2022 - Present\n"
        "- Built entity extraction pipelines using Python and spaCy.\n"
        "- Deployed inference APIs with FastAPI and Docker.\n"
        "ML Engineer\n"
        "DataForge | Jun 2020 - Dec 2021\n"
        "- Trained PyTorch text classifiers."
    )
    ref = date(2025, 1, 15)
    items = parse_experience(exp_text, reference_date=ref)

    assert len(items) == 2
    assert items[0].title == "Senior NLP Engineer"
    assert items[0].company == "NovaTech"
    assert items[0].location == "San Francisco, CA"
    assert items[0].is_current is True
    assert items[0].start_date == "2022-01"
    assert items[0].duration_months == 37
    assert {"Python", "spaCy", "FastAPI", "Docker"} <= set(items[0].extracted_skills)

    assert items[1].title == "ML Engineer"
    assert items[1].company == "DataForge"
    assert items[1].start_date == "2020-06"
    assert items[1].end_date == "2021-12"
    assert items[1].duration_months == 19
    assert "PyTorch" in items[1].extracted_skills


def test_calculate_total_experience_merges_overlapping_intervals() -> None:
    items = [
        ExperienceItem(start_date="2020-01", end_date="2021-12", is_current=False),
        ExperienceItem(start_date="2021-01", end_date="2022-12", is_current=False),
    ]
    years = calculate_total_experience_years(items)
    assert years == 3.0


def test_parse_education_extracts_degree_field_gpa_and_institution() -> None:
    edu_text = (
        "M.S. in Computer Science, Stanford University (2019 - 2021)\n"
        "GPA: 3.92/4.0\n"
        "B.Tech in Electronics Engineering, IIT Delhi, 2019 | CGPA: 8.8/10"
    )
    items = parse_education(edu_text)

    assert len(items) == 2
    assert items[0].degree == "M.S."
    assert items[0].field_of_study == "Computer Science"
    assert items[0].institution == "Stanford University"
    assert items[0].start_date == "2019"
    assert items[0].end_date == "2021"
    assert items[0].gpa == "3.92/4.0"

    assert items[1].degree == "B.Tech"
    assert items[1].field_of_study == "Electronics Engineering"
    assert items[1].institution == "IIT Delhi"
    assert items[1].end_date == "2019"
    assert items[1].gpa == "8.8/10"


def test_parse_projects_certifications_and_languages() -> None:
    proj_text = (
        "Semantic Resume Search | https://github.com/user/resume-search\n"
        "- Built vector indexing with FAISS, Python, and FastAPI."
    )
    projects = parse_projects(proj_text)
    assert len(projects) == 1
    assert projects[0].name == "Semantic Resume Search"
    assert projects[0].url == "https://github.com/user/resume-search"
    assert {"FAISS", "Python", "FastAPI"} <= set(projects[0].technologies)

    certs = parse_certifications("- AWS Certified Solutions Architect\n- CKA")
    assert certs == ["AWS Certified Solutions Architect", "CKA"]

    langs = parse_languages("English, Hindi, German")
    assert langs == ["English", "Hindi", "German"]
