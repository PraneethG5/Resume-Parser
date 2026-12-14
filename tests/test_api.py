"""Tests for the FastAPI REST API and Web UI routes."""

from __future__ import annotations

from io import BytesIO

import pymupdf
from docx import Document
from fastapi.testclient import TestClient

from resume_parser.api import app, create_app

client = TestClient(app)


def test_ui_and_health_endpoints() -> None:
    root_res = client.get("/")
    assert root_res.status_code == 200
    assert "NLP Resume Parser" in root_res.text
    assert root_res.headers["x-content-type-options"] == "nosniff"
    assert root_res.headers["x-frame-options"] == "DENY"

    health_res = client.get("/api/health")
    assert health_res.status_code == 200
    body = health_res.json()
    assert body["status"] == "ok"
    assert ".pdf" in body["supported_extensions"]
    assert body["limits"]["max_upload_mb"] == 10


def test_api_parse_pdf_and_docx_uploads() -> None:
    pdf_doc = pymupdf.open()
    page = pdf_doc.new_page(width=595, height=842)
    page.insert_text((50, 50), "Priya Sharma", fontsize=16, fontname="hebo")
    page.insert_text((50, 72), "priya@example.com | San Francisco, CA", fontsize=10, fontname="helv")
    page.insert_text((50, 105), "SKILLS", fontsize=12, fontname="hebo")
    page.insert_text((50, 125), "Python, spaCy, FastAPI, Docker", fontsize=10, fontname="helv")
    pdf_bytes = pdf_doc.tobytes()
    pdf_doc.close()

    res_pdf = client.post(
        "/api/parse",
        files={"file": ("resume.pdf", pdf_bytes, "application/pdf")},
    )
    assert res_pdf.status_code == 200
    parsed = res_pdf.json()["parsed"]
    assert parsed["contact"]["full_name"] == "Priya Sharma"
    assert parsed["contact"]["email"] == "priya@example.com"
    assert {"Python", "spaCy", "FastAPI", "Docker"} <= {
        s["canonical_name"] for s in parsed["skills"]
    }

    docx_doc = Document()
    docx_doc.add_paragraph("Marcus Chen")
    docx_doc.add_paragraph("marcus@example.com")
    docx_doc.add_paragraph("SKILLS")
    docx_doc.add_paragraph("Go, Kubernetes, PostgreSQL")
    buf = BytesIO()
    docx_doc.save(buf)

    res_docx = client.post(
        "/api/parse",
        files={
            "file": (
                "resume.docx",
                buf.getvalue(),
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            )
        },
    )
    assert res_docx.status_code == 200
    assert res_docx.json()["parsed"]["contact"]["full_name"] == "Marcus Chen"


def test_api_parse_rejects_unsupported_and_empty_uploads() -> None:
    bad_res = client.post(
        "/api/parse",
        files={"file": ("notes.xyz", b"hello", "application/octet-stream")},
    )
    assert bad_res.status_code == 400

    empty_res = client.post(
        "/api/parse",
        files={"file": ("empty.txt", b"", "text/plain")},
    )
    assert empty_res.status_code == 400


def test_api_match_and_analyze_text_endpoints() -> None:
    resume_bytes = (
        b"Jordan Lee\njordan@example.com\n\nSKILLS\nPython, FastAPI, PostgreSQL\n"
        b"EXPERIENCE\nBackend Engineer | Acme | Jan 2022 - Jan 2025\n"
    )
    res_match = client.post(
        "/api/match",
        files={"file": ("jordan.txt", resume_bytes, "text/plain")},
        data={
            "jd_text": "Need Python, FastAPI, Docker, and 2+ years experience.",
            "similarity_method": "tfidf",
        },
    )
    assert res_match.status_code == 200
    payload = res_match.json()
    assert payload["parsed"]["contact"]["full_name"] == "Jordan Lee"
    assert "Python" in payload["match"]["matched_skills"]
    assert "Docker" in payload["match"]["missing_skills"]

    res_text = client.post(
        "/api/analyze-text",
        json={
            "text": "Elena Rostova\nelena@example.com\nSKILLS\nPyTorch, spaCy, NLP",
            "jd_text": "Looking for PyTorch and spaCy NLP skills.",
            "similarity_method": "tfidf",
        },
    )
    assert res_text.status_code == 200
    text_payload = res_text.json()
    assert text_payload["parsed"]["contact"]["full_name"] == "Elena Rostova"
    assert text_payload["match"]["skill_score"] == 100.0


def test_api_security_validation_and_rate_limiting() -> None:
    spoofed_pdf = client.post(
        "/api/parse",
        files={"file": ("../../evil.pdf", b"not-a-real-pdf-binary", "application/pdf")},
    )
    assert spoofed_pdf.status_code == 400

    spoofed_docx = client.post(
        "/api/parse",
        files={"file": ("resume.docx", b"not-a-zip", "application/octet-stream")},
    )
    assert spoofed_docx.status_code == 400

    binary_txt = client.post(
        "/api/parse",
        files={"file": ("resume.txt", b"hello\x00world", "text/plain")},
    )
    assert binary_txt.status_code == 400

    oversized_upload = client.post(
        "/api/parse",
        files={"file": ("big.txt", b"a" * (10 * 1024 * 1024 + 100), "text/plain")},
    )
    assert oversized_upload.status_code == 413

    blank_text = client.post("/api/analyze-text", json={"text": "   \n  "})
    assert blank_text.status_code == 422

    limited_client = TestClient(create_app(rate_limit=2, rate_window_seconds=60, global_cap=10))
    payload = {"text": "Alex Rivera\nalex@example.com\nSKILLS\nPython"}
    assert limited_client.post("/api/analyze-text", json=payload).status_code == 200
    assert limited_client.post("/api/analyze-text", json=payload).status_code == 200
    blocked = limited_client.post("/api/analyze-text", json=payload)
    assert blocked.status_code == 429
    assert "retry-after" in blocked.headers

    capped_client = TestClient(create_app(rate_limit=50, rate_window_seconds=60, global_cap=1))
    assert capped_client.post("/api/analyze-text", json=payload).status_code == 200
    assert capped_client.post("/api/analyze-text", json=payload).status_code == 429
