"""Pydantic data contracts for ingestion, NLP extraction, and JD matching."""

from __future__ import annotations

from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


class SectionType(str, Enum):
    """Canonical resume section categories."""

    HEADER = "header"
    SUMMARY = "summary"
    EXPERIENCE = "experience"
    EDUCATION = "education"
    SKILLS = "skills"
    PROJECTS = "projects"
    CERTIFICATIONS = "certifications"
    AWARDS = "awards"
    PUBLICATIONS = "publications"
    LANGUAGES = "languages"
    OTHER = "other"


class ContactInfo(BaseModel):
    """Candidate contact details and profile URLs."""

    full_name: Optional[str] = None
    email: Optional[str] = None
    phone: Optional[str] = None
    location: Optional[str] = None
    linkedin: Optional[str] = None
    github: Optional[str] = None
    portfolio: Optional[str] = None
    other_links: list[str] = Field(default_factory=list)


class SkillMatch(BaseModel):
    """Normalized skill extracted from resume text."""

    canonical_name: str
    category: str
    matched_alias: str
    confidence: float = Field(ge=0.0, le=1.0, default=1.0)
    source_section: SectionType = SectionType.OTHER


class ExperienceItem(BaseModel):
    """Structured work experience entry."""

    title: Optional[str] = None
    company: Optional[str] = None
    location: Optional[str] = None
    start_date: Optional[str] = None
    end_date: Optional[str] = None
    is_current: bool = False
    duration_months: Optional[int] = Field(default=None, ge=0)
    bullets: list[str] = Field(default_factory=list)
    extracted_skills: list[str] = Field(default_factory=list)
    raw_text: str = ""


class EducationItem(BaseModel):
    """Structured education entry."""

    institution: Optional[str] = None
    degree: Optional[str] = None
    field_of_study: Optional[str] = None
    start_date: Optional[str] = None
    end_date: Optional[str] = None
    gpa: Optional[str] = None
    raw_text: str = ""


class ProjectItem(BaseModel):
    """Structured project entry."""

    name: Optional[str] = None
    description: str = ""
    technologies: list[str] = Field(default_factory=list)
    url: Optional[str] = None


class EntitySpan(BaseModel):
    """Character-offset span for UI highlighting and traceability."""

    text: str
    label: str
    start_char: int = Field(ge=0)
    end_char: int = Field(ge=0)
    source: str = "ner"


class ParsedResume(BaseModel):
    """Top-level structured output of the resume parser."""

    source_filename: Optional[str] = None
    file_type: Optional[str] = None
    raw_text: str = ""
    normalized_text: str = ""
    contact: ContactInfo = Field(default_factory=ContactInfo)
    summary: Optional[str] = None
    total_experience_years: float = Field(default=0.0, ge=0.0)
    experience: list[ExperienceItem] = Field(default_factory=list)
    education: list[EducationItem] = Field(default_factory=list)
    skills: list[SkillMatch] = Field(default_factory=list)
    projects: list[ProjectItem] = Field(default_factory=list)
    certifications: list[str] = Field(default_factory=list)
    languages: list[str] = Field(default_factory=list)
    raw_sections: dict[str, str] = Field(default_factory=dict)
    entities: list[EntitySpan] = Field(default_factory=list)
    parsing_warnings: list[str] = Field(default_factory=list)
    confidence_scores: dict[str, float] = Field(default_factory=dict)


class MatchResult(BaseModel):
    """Resume-vs-Job-Description evaluation output."""

    overall_score: float = Field(ge=0.0, le=100.0)
    skill_score: float = Field(ge=0.0, le=100.0)
    semantic_score: float = Field(ge=0.0, le=100.0)
    experience_score: float = Field(ge=0.0, le=100.0)
    matched_skills: list[str] = Field(default_factory=list)
    missing_skills: list[str] = Field(default_factory=list)
    bonus_skills: list[str] = Field(default_factory=list)
    required_years: Optional[float] = None
    candidate_years: float = 0.0
    similarity_method: str = "embeddings"
    summary: str = ""
