"""FastAPI REST API and static Web UI server for resume parsing and JD matching."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel, Field

from resume_parser import __version__
from resume_parser.ingestion import SUPPORTED_EXTENSIONS
from resume_parser.matcher import match_resume_to_jd, score_resume_against_jd
from resume_parser.nlp import parse_resume, parse_resume_text

_STATIC_DIR = Path(__file__).resolve().parent / "static"
_INDEX_HTML = _STATIC_DIR / "index.html"
_MAX_UPLOAD_BYTES = 10 * 1024 * 1024


class AnalyzeTextRequest(BaseModel):
    """JSON payload for direct text parsing and optional JD scoring."""

    text: str = Field(..., min_length=1)
    jd_text: Optional[str] = None
    similarity_method: str = "auto"


def _validate_upload(file: UploadFile, content: bytes) -> str:
    filename = file.filename or "resume.txt"
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Unsupported file type '{ext}'. Supported formats: "
                f"{', '.join(sorted(SUPPORTED_EXTENSIONS))}"
            ),
        )
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(content) > _MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Uploaded file exceeds 10 MB limit.")
    return filename


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    application = FastAPI(
        title="Resume Parser & JD Matcher",
        version=__version__,
        description="Hybrid NLP Resume Parser and Job Description Matcher API.",
    )

    @application.get("/", response_class=HTMLResponse)
    async def serve_ui():
        if _INDEX_HTML.exists():
            return FileResponse(_INDEX_HTML, media_type="text/html")
        return HTMLResponse("<h1>Resume Parser API</h1><p>UI bundle not found.</p>")

    @application.get("/api/health")
    async def health() -> dict[str, object]:
        return {
            "status": "ok",
            "version": __version__,
            "supported_extensions": sorted(SUPPORTED_EXTENSIONS),
        }

    @application.post("/api/parse")
    async def api_parse(file: UploadFile = File(...)) -> dict[str, object]:
        content = await file.read()
        filename = _validate_upload(file, content)
        try:
            parsed = parse_resume(content, filename=filename)
        except Exception as exc:
            raise HTTPException(status_code=422, detail=f"Failed to parse resume: {exc}") from exc
        return {"parsed": parsed.model_dump()}

    @application.post("/api/match")
    async def api_match(
        file: UploadFile = File(...),
        jd_text: str = Form(...),
        similarity_method: str = Form("auto"),
    ) -> dict[str, object]:
        if not jd_text.strip():
            raise HTTPException(status_code=400, detail="Job description text cannot be empty.")
        if similarity_method not in {"auto", "embeddings", "tfidf"}:
            raise HTTPException(
                status_code=400,
                detail="similarity_method must be 'auto', 'embeddings', or 'tfidf'.",
            )
        content = await file.read()
        filename = _validate_upload(file, content)
        try:
            parsed, result = match_resume_to_jd(
                content,
                jd_text,
                filename=filename,
                similarity_method=similarity_method,
            )
        except Exception as exc:
            raise HTTPException(status_code=422, detail=f"Failed to match resume: {exc}") from exc
        return {
            "parsed": parsed.model_dump(),
            "match": result.model_dump(),
        }

    @application.post("/api/analyze-text")
    async def api_analyze_text(payload: AnalyzeTextRequest) -> dict[str, object]:
        if payload.similarity_method not in {"auto", "embeddings", "tfidf"}:
            raise HTTPException(
                status_code=400,
                detail="similarity_method must be 'auto', 'embeddings', or 'tfidf'.",
            )
        parsed = parse_resume_text(payload.text, filename="pasted_resume.txt")
        response: dict[str, object] = {"parsed": parsed.model_dump()}
        if payload.jd_text and payload.jd_text.strip():
            match = score_resume_against_jd(
                parsed,
                payload.jd_text,
                similarity_method=payload.similarity_method,
            )
            response["match"] = match.model_dump()
        return response

    return application


app = create_app()
