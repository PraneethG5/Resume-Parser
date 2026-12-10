"""Hybrid resume-to-job-description scorer combining skill coverage and semantic similarity."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from resume_parser.matcher.jd_parser import ParsedJobDescription, parse_job_description
from resume_parser.nlp.pipeline import parse_resume
from resume_parser.schemas import MatchResult, ParsedResume

DEFAULT_EMBEDDING_MODEL = "all-MiniLM-L6-v2"


@lru_cache(maxsize=1)
def _load_embedding_model(model_name: str = DEFAULT_EMBEDDING_MODEL):
    from sentence_transformers import SentenceTransformer

    try:
        return SentenceTransformer(model_name, local_files_only=True)
    except Exception:
        return SentenceTransformer(model_name)


def _resume_representation(resume: ParsedResume) -> str:
    parts: list[str] = []
    if resume.summary:
        parts.append(resume.summary)
    if resume.skills:
        parts.append("Skills: " + ", ".join(s.canonical_name for s in resume.skills))
    for exp in resume.experience:
        header = " ".join(v for v in (exp.title, exp.company) if v)
        if header:
            parts.append(header)
        if exp.bullets:
            parts.append(" ".join(exp.bullets))
    if not parts and resume.normalized_text:
        parts.append(resume.normalized_text)
    return "\n".join(parts).strip() or resume.raw_text


def _tfidf_similarity(resume_text: str, jd_text: str) -> float:
    if not resume_text.strip() or not jd_text.strip():
        return 0.0
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=1)
    matrix = vectorizer.fit_transform([resume_text, jd_text])
    raw_sim = float(cosine_similarity(matrix[0:1], matrix[1:2])[0][0])
    scaled = (raw_sim - 0.04) / (0.55 - 0.04)
    return round(max(0.0, min(1.0, scaled)) * 100.0, 2)


def _embedding_similarity(resume_text: str, jd_text: str, model_name: str = DEFAULT_EMBEDDING_MODEL) -> float:
    if not resume_text.strip() or not jd_text.strip():
        return 0.0
    model = _load_embedding_model(model_name)
    embeddings = model.encode([resume_text, jd_text], normalize_embeddings=True)
    raw_sim = float(embeddings[0] @ embeddings[1])
    scaled = (raw_sim - 0.15) / (0.82 - 0.15)
    return round(max(0.0, min(1.0, scaled)) * 100.0, 2)


def _compute_skill_metrics(
    resume: ParsedResume,
    jd: ParsedJobDescription,
) -> tuple[float, list[str], list[str], list[str]]:
    resume_skill_names = [s.canonical_name for s in resume.skills]
    resume_set = set(resume_skill_names)
    jd_set = set(jd.all_skills)

    matched = [skill for skill in jd.all_skills if skill in resume_set]
    missing = [skill for skill in jd.all_skills if skill not in resume_set]
    bonus = [skill for skill in resume_skill_names if skill not in jd_set]

    if not jd.all_skills:
        return 0.0, matched, missing, bonus

    total_weight = 0.0
    earned_weight = 0.0
    req_set = set(jd.required_skills)

    for skill in jd.all_skills:
        weight = 2.0 if skill in req_set else 1.0
        total_weight += weight
        if skill in resume_set:
            earned_weight += weight

    skill_score = round((earned_weight / total_weight) * 100.0, 2) if total_weight > 0 else 0.0
    return skill_score, matched, missing, bonus


def _compute_experience_score(candidate_years: float, required_years: float | None) -> float:
    if required_years is None or required_years <= 0:
        return 100.0 if candidate_years > 0 else 75.0
    if candidate_years >= required_years:
        return 100.0
    return round(min(100.0, max(0.0, (candidate_years / required_years) * 100.0)), 2)


def _build_summary(
    overall: float,
    matched: list[str],
    missing: list[str],
    candidate_years: float,
    required_years: float | None,
) -> str:
    parts = [f"Overall match: {overall:.1f}/100."]
    if matched:
        parts.append(f"Matched {len(matched)} JD skills ({', '.join(matched[:6])}).")
    if missing:
        parts.append(f"Missing {len(missing)} JD skills ({', '.join(missing[:6])}).")
    if required_years is not None:
        parts.append(
            f"Experience: {candidate_years:.1f} yrs vs {required_years:.1f}+ yrs requested."
        )
    return " ".join(parts)


def score_resume_against_jd(
    resume: ParsedResume,
    jd_text: str,
    similarity_method: str = "auto",
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
) -> MatchResult:
    """Score a ParsedResume against raw job description text."""
    jd = parse_job_description(jd_text)
    skill_score, matched, missing, bonus = _compute_skill_metrics(resume, jd)
    experience_score = _compute_experience_score(resume.total_experience_years, jd.required_years)

    resume_repr = _resume_representation(resume)
    used_method = similarity_method

    if similarity_method == "tfidf":
        semantic_score = _tfidf_similarity(resume_repr, jd_text)
    elif similarity_method == "embeddings":
        semantic_score = _embedding_similarity(resume_repr, jd_text, model_name=embedding_model)
    else:
        try:
            semantic_score = _embedding_similarity(resume_repr, jd_text, model_name=embedding_model)
            used_method = "embeddings"
        except Exception:
            semantic_score = _tfidf_similarity(resume_repr, jd_text)
            used_method = "tfidf"

    if jd.all_skills:
        overall = round(0.50 * skill_score + 0.35 * semantic_score + 0.15 * experience_score, 2)
    else:
        overall = round(0.75 * semantic_score + 0.25 * experience_score, 2)

    summary = _build_summary(
        overall=overall,
        matched=matched,
        missing=missing,
        candidate_years=resume.total_experience_years,
        required_years=jd.required_years,
    )

    return MatchResult(
        overall_score=overall,
        skill_score=skill_score,
        semantic_score=semantic_score,
        experience_score=experience_score,
        matched_skills=matched,
        missing_skills=missing,
        bonus_skills=bonus,
        required_years=jd.required_years,
        candidate_years=resume.total_experience_years,
        similarity_method=used_method,
        summary=summary,
    )


def match_resume_to_jd(
    source: str | Path | bytes,
    jd_text: str,
    filename: str | None = None,
    similarity_method: str = "auto",
) -> tuple[ParsedResume, MatchResult]:
    """Parse a resume file and compute its MatchResult against a job description."""
    resume = parse_resume(source, filename=filename)
    result = score_resume_against_jd(resume, jd_text, similarity_method=similarity_method)
    return resume, result
