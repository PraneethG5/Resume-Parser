"""Tests for Pydantic output schemas."""

from resume_parser.schemas import (
    ContactInfo,
    EducationItem,
    ExperienceItem,
    MatchResult,
    ParsedResume,
    SectionType,
    SkillMatch,
)


def test_parsed_resume_defaults_and_serialization() -> None:
    resume = ParsedResume(
        source_filename="alice.pdf",
        file_type="pdf",
        contact=ContactInfo(full_name="Alice Johnson", email="alice@example.com"),
        experience=[
            ExperienceItem(
                title="Senior ML Engineer",
                company="Acme AI",
                start_date="2021-03",
                is_current=True,
                duration_months=45,
                bullets=["Built NLP pipelines in Python."],
                extracted_skills=["Python", "NLP"],
            )
        ],
        education=[
            EducationItem(
                institution="State University",
                degree="M.S.",
                field_of_study="Computer Science",
                end_date="2020",
            )
        ],
        skills=[
            SkillMatch(
                canonical_name="Python",
                category="Programming Languages",
                matched_alias="python",
                confidence=1.0,
                source_section=SectionType.SKILLS,
            )
        ],
        total_experience_years=3.75,
    )

    data = resume.model_dump()
    assert data["contact"]["full_name"] == "Alice Johnson"
    assert data["skills"][0]["source_section"] == "skills"
    roundtrip = ParsedResume.model_validate_json(resume.model_dump_json())
    assert roundtrip == resume


def test_match_result_bounds() -> None:
    match = MatchResult(
        overall_score=82.5,
        skill_score=80.0,
        semantic_score=85.0,
        experience_score=90.0,
        matched_skills=["Python", "FastAPI"],
        missing_skills=["Kubernetes"],
    )
    assert 0.0 <= match.overall_score <= 100.0
