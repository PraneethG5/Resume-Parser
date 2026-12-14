"""FastAPI REST API and static Web UI server for resume parsing and JD matching."""

from __future__ import annotations

import asyncio
import logging
import os
import threading
import time
import zipfile
from collections import defaultdict, deque
from io import BytesIO
from pathlib import Path
from typing import Optional

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel, Field, field_validator
from starlette.concurrency import run_in_threadpool

from resume_parser import __version__
from resume_parser.ingestion import SUPPORTED_EXTENSIONS
from resume_parser.matcher import match_resume_to_jd, score_resume_against_jd
from resume_parser.nlp import parse_resume, parse_resume_text

logger = logging.getLogger(__name__)

_STATIC_DIR = Path(__file__).resolve().parent / "static"
_INDEX_HTML = _STATIC_DIR / "index.html"
_MAX_UPLOAD_BYTES = 10 * 1024 * 1024
_MAX_DOCX_UNCOMPRESSED_BYTES = 50 * 1024 * 1024
_MAX_RESUME_TEXT_CHARS = 150_000
_MAX_JD_TEXT_CHARS = 50_000
_UPLOAD_CHUNK_BYTES = 64 * 1024
_ALLOWED_SIMILARITY_METHODS = {"auto", "embeddings", "tfidf"}


class SlidingWindowRateLimiter:
    """Thread-safe per-IP sliding-window rate limiter and global request cap."""

    def __init__(
        self,
        max_requests: int = 30,
        window_seconds: int = 60,
        global_cap: int = 2000,
        global_window_seconds: int = 86400,
    ) -> None:
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self.global_cap = global_cap
        self.global_window_seconds = global_window_seconds
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._global_hits: deque[float] = deque()
        self._lock = threading.Lock()

    def check(self, client_key: str) -> int | None:
        """Record a hit or return retry-after seconds if limited."""
        now = time.monotonic()
        with self._lock:
            if self.global_cap > 0:
                g_cutoff = now - self.global_window_seconds
                while self._global_hits and self._global_hits[0] <= g_cutoff:
                    self._global_hits.popleft()
                if len(self._global_hits) >= self.global_cap:
                    retry = max(1, int(self._global_hits[0] + self.global_window_seconds - now))
                    return retry

            if self.max_requests > 0:
                bucket = self._hits[client_key]
                cutoff = now - self.window_seconds
                while bucket and bucket[0] <= cutoff:
                    bucket.popleft()
                if len(bucket) >= self.max_requests:
                    retry = max(1, int(bucket[0] + self.window_seconds - now))
                    return retry
                bucket.append(now)

            if self.global_cap > 0:
                self._global_hits.append(now)
        return None


class AnalyzeTextRequest(BaseModel):
    """JSON payload for direct text parsing and optional JD scoring."""

    text: str = Field(..., min_length=1, max_length=_MAX_RESUME_TEXT_CHARS)
    jd_text: Optional[str] = Field(default=None, max_length=_MAX_JD_TEXT_CHARS)
    similarity_method: str = "auto"

    @field_validator("text")
    @classmethod
    def _validate_non_blank_text(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Resume text cannot be blank.")
        return value

    @field_validator("similarity_method")
    @classmethod
    def _validate_method(cls, value: str) -> str:
        if value not in _ALLOWED_SIMILARITY_METHODS:
            raise ValueError("similarity_method must be 'auto', 'embeddings', or 'tfidf'.")
        return value


async def _read_upload_bounded(file: UploadFile, max_bytes: int = _MAX_UPLOAD_BYTES) -> bytes:
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = await file.read(_UPLOAD_CHUNK_BYTES)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"Uploaded file exceeds {max_bytes // (1024 * 1024)} MB limit.",
            )
        chunks.append(chunk)
    return b"".join(chunks)


def _validate_file_signature(ext: str, content: bytes) -> None:
    if ext == ".pdf":
        header = content[:16].lstrip(b"\xef\xbb\xbf \t\r\n")
        if not header.startswith(b"%PDF-"):
            raise HTTPException(status_code=400, detail="Invalid PDF file signature.")
    elif ext == ".docx":
        if not content.startswith(b"PK\x03\x04"):
            raise HTTPException(status_code=400, detail="Invalid DOCX archive signature.")
        try:
            with zipfile.ZipFile(BytesIO(content)) as zf:
                names = set(zf.namelist())
                if "word/document.xml" not in names:
                    raise HTTPException(status_code=400, detail="Invalid DOCX structure.")
                total_uncompressed = sum(info.file_size for info in zf.infolist())
                if total_uncompressed > _MAX_DOCX_UNCOMPRESSED_BYTES:
                    raise HTTPException(status_code=413, detail="DOCX uncompressed content exceeds safety limit.")
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=400, detail="Corrupted DOCX file.") from exc
    elif ext == ".txt":
        if b"\x00" in content[:8192]:
            raise HTTPException(status_code=400, detail="Invalid plain-text file content.")


def _validate_upload(file: UploadFile, content: bytes) -> str:
    safe_name = Path(file.filename or "resume.txt").name or "resume.txt"
    ext = Path(safe_name).suffix.lower()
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
    _validate_file_signature(ext, content)
    return safe_name


def create_app(
    rate_limit: int | None = None,
    rate_window_seconds: int = 60,
    global_cap: int | None = None,
    max_concurrent: int = 4,
) -> FastAPI:
    """Create and configure the FastAPI application."""
    resolved_rate_limit = (
        rate_limit
        if rate_limit is not None
        else int(os.getenv("RESUME_PARSER_RATE_LIMIT", "30"))
    )
    resolved_global_cap = (
        global_cap
        if global_cap is not None
        else int(os.getenv("RESUME_PARSER_GLOBAL_CAP", "2000"))
    )

    limiter = SlidingWindowRateLimiter(
        max_requests=resolved_rate_limit,
        window_seconds=rate_window_seconds,
        global_cap=resolved_global_cap,
    )
    inference_semaphore = asyncio.Semaphore(max(1, max_concurrent))

    application = FastAPI(
        title="Resume Parser & JD Matcher",
        version=__version__,
        description="Hybrid NLP Resume Parser and Job Description Matcher API.",
    )

    @application.middleware("http")
    async def add_security_headers(request: Request, call_next):
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"
        return response

    def enforce_rate_limit(request: Request) -> None:
        client_host = request.client.host if request.client else "unknown"
        retry_after = limiter.check(client_host)
        if retry_after is not None:
            raise HTTPException(
                status_code=429,
                detail="Rate limit or usage cap exceeded. Please retry later.",
                headers={"Retry-After": str(retry_after)},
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
            "limits": {
                "max_upload_mb": _MAX_UPLOAD_BYTES // (1024 * 1024),
                "max_resume_chars": _MAX_RESUME_TEXT_CHARS,
                "max_jd_chars": _MAX_JD_TEXT_CHARS,
                "rate_limit_per_window": resolved_rate_limit,
                "window_seconds": rate_window_seconds,
            },
        }

    @application.post("/api/parse", dependencies=[Depends(enforce_rate_limit)])
    async def api_parse(file: UploadFile = File(...)) -> dict[str, object]:
        content = await _read_upload_bounded(file)
        filename = _validate_upload(file, content)
        try:
            async with inference_semaphore:
                parsed = await run_in_threadpool(parse_resume, content, filename=filename)
        except Exception as exc:
            logger.exception("Resume parsing failed for upload %s", filename)
            raise HTTPException(status_code=422, detail="Unable to parse the uploaded resume.") from exc
        return {"parsed": parsed.model_dump()}

    @application.post("/api/match", dependencies=[Depends(enforce_rate_limit)])
    async def api_match(
        file: UploadFile = File(...),
        jd_text: str = Form(...),
        similarity_method: str = Form("auto"),
    ) -> dict[str, object]:
        if not jd_text.strip():
            raise HTTPException(status_code=400, detail="Job description text cannot be empty.")
        if len(jd_text) > _MAX_JD_TEXT_CHARS:
            raise HTTPException(
                status_code=413,
                detail=f"Job description exceeds {_MAX_JD_TEXT_CHARS} character limit.",
            )
        if similarity_method not in _ALLOWED_SIMILARITY_METHODS:
            raise HTTPException(
                status_code=400,
                detail="similarity_method must be 'auto', 'embeddings', or 'tfidf'.",
            )
        content = await _read_upload_bounded(file)
        filename = _validate_upload(file, content)
        try:
            async with inference_semaphore:
                parsed, result = await run_in_threadpool(
                    match_resume_to_jd,
                    content,
                    jd_text,
                    filename=filename,
                    similarity_method=similarity_method,
                )
        except Exception as exc:
            logger.exception("Resume matching failed for upload %s", filename)
            raise HTTPException(status_code=422, detail="Unable to process the uploaded resume.") from exc
        return {
            "parsed": parsed.model_dump(),
            "match": result.model_dump(),
        }

    @application.post("/api/analyze-text", dependencies=[Depends(enforce_rate_limit)])
    async def api_analyze_text(payload: AnalyzeTextRequest) -> dict[str, object]:
        try:
            async with inference_semaphore:
                parsed = await run_in_threadpool(
                    parse_resume_text, payload.text, filename="pasted_resume.txt"
                )
                response: dict[str, object] = {"parsed": parsed.model_dump()}
                if payload.jd_text and payload.jd_text.strip():
                    match = await run_in_threadpool(
                        score_resume_against_jd,
                        parsed,
                        payload.jd_text,
                        similarity_method=payload.similarity_method,
                    )
                    response["match"] = match.model_dump()
        except Exception as exc:
            logger.exception("Text analysis failed")
            raise HTTPException(status_code=422, detail="Unable to analyze resume text.") from exc
        return response

    return application


app = create_app()
