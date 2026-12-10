"""Tests for job description parsing and hybrid resume-to-JD scoring."""

from __future__ import annotations

from pathlib import Path

from resume_parser import match_resume_to_jd, parse_resume_text, score_resume_against_jd
from resume_parser.matcher import parse_job_description


def test_parse_job_description_splits_required_and_preferred_skills() -> None:
    jd_text = (
        "Senior NLP Engineer\n"
        "Requirements:\n"
        "- 4+ years of experience building production ML services\n"
        "- Strong Python, spaCy, PyTorch, and FastAPI skills\n"
        "Preferred:\n"
        "- Experience with Kubernetes (k8s) and Docker\n"
    )
    parsed_jd = parse_job_description(jd_text)

    assert parsed_jd.required_years == 4.0
    assert {"Python", "spaCy", "PyTorch", "FastAPI"} <= set(parsed_jd.required_skills)
    assert {"Kubernetes", "Docker"} <= set(parsed_jd.preferred_skills)
    assert "Kubernetes" not in parsed_jd.required_skills


def test_score_resume_against_jd_ranks_strong_match_higher() -> None:
    strong_resume = parse_resume_text(
        "Priya Sharma\n"
        "priya@example.com\n"
        "SUMMARY\n"
        "Senior NLP Engineer building production entity extraction and FastAPI services.\n"
        "SKILLS\n"
        "Python, spaCy, PyTorch, FastAPI, Docker, PostgreSQL\n"
        "EXPERIENCE\n"
        "Senior NLP Engineer | NovaTech | Jan 2021 - Jan 2025\n"
        "- Built spaCy NER pipelines and FastAPI inference microservices.\n"
    )
    weak_resume = parse_resume_text(
        "Sam Taylor\n"
        "sam@example.com\n"
        "SUMMARY\n"
        "Frontend UI Designer focused on marketing websites.\n"
        "SKILLS\n"
        "JavaScript, React, CSS\n"
        "EXPERIENCE\n"
        "UI Designer | WebStudio | Jan 2023 - Jan 2024\n"
        "- Designed responsive landing pages.\n"
    )
    jd_text = (
        "Requirements:\n"
        "- 3+ years of experience in NLP and backend APIs\n"
        "- Python, spaCy, PyTorch, FastAPI\n"
        "Nice to have:\n"
        "- Docker, Kubernetes\n"
    )

    strong_match = score_resume_against_jd(strong_resume, jd_text, similarity_method="tfidf")
    weak_match = score_resume_against_jd(weak_resume, jd_text, similarity_method="tfidf")

    assert strong_match.overall_score > weak_match.overall_score
    assert strong_match.skill_score > weak_match.skill_score
    assert {"Python", "spaCy", "PyTorch", "FastAPI", "Docker"} <= set(strong_match.matched_skills)
    assert "Kubernetes" in strong_match.missing_skills
    assert "PostgreSQL" in strong_match.bonus_skills
    assert strong_match.experience_score == 100.0
    assert weak_match.experience_score < 100.0
    assert strong_match.similarity_method == "tfidf"


def test_match_resume_to_jd_from_file(tmp_path: Path) -> None:
    resume_path = tmp_path / "candidate.txt"
    resume_path.write_text(
        "Alex Rivera\nalex@example.com\n\nSKILLS\nPython, FastAPI, PostgreSQL, Docker\n",
        encoding="utf-8",
    )
    jd_text = "Backend Engineer: Python, FastAPI, PostgreSQL, 2+ years experience."
    parsed, result = match_resume_to_jd(resume_path, jd_text, similarity_method="tfidf")

    assert parsed.contact.full_name == "Alex Rivera"
    assert result.skill_score == 100.0
    assert result.missing_skills == []


def test_embeddings_similarity_backend_runs() -> None:
    resume = parse_resume_text(
        "Priya Sharma\npriya@example.com\nSKILLS\nPython, PyTorch, spaCy, FastAPI\n"
    )
    jd = "Looking for a Python NLP Engineer experienced in spaCy and PyTorch."
    result = score_resume_against_jd(resume, jd, similarity_method="embeddings")
    assert result.similarity_method == "embeddings"
    assert result.semantic_score > 0.0
