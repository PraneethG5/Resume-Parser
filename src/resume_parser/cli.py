"""Command-line interface for parsing resumes and scoring job description fit."""

from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.table import Table

from resume_parser.matcher import match_resume_to_jd
from resume_parser.nlp import parse_resume

app = typer.Typer(
    name="resume-parser",
    help="Hybrid NLP Resume Parser and Job Description Matcher.",
    no_args_is_help=True,
)
console = Console()


class _HealthHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        if self.path == "/health":
            payload = b'{"status":"ok","mode":"cli-health-preview"}'
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return
        self.send_response(404)
        self.end_headers()

    def log_message(self, format: str, *args: object) -> None:
        return


def _serve_health_preview(host: str, port: int) -> None:
    server = HTTPServer((host, port), _HealthHandler)
    console.print(f"Health preview listening at http://{host}:{port}/health (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.server_close()


@app.command()
def parse(
    resume_path: Path = typer.Argument(..., exists=True, readable=True, help="Path to PDF, DOCX, or TXT resume."),
    out: Optional[Path] = typer.Option(None, "--out", "-o", help="Write parsed JSON to a file."),
    compact: bool = typer.Option(False, "--compact", help="Emit compact single-line JSON."),
) -> None:
    """Parse a resume into structured JSON."""
    parsed = parse_resume(resume_path)
    indent = None if compact else 2
    payload = parsed.model_dump_json(indent=indent)

    if out is not None:
        out.write_text(payload, encoding="utf-8")
        console.print(f"[green]Saved parsed resume JSON to[/green] {out}")
    else:
        typer.echo(payload)


@app.command()
def match(
    resume_path: Path = typer.Argument(..., exists=True, readable=True, help="Path to PDF, DOCX, or TXT resume."),
    jd: str = typer.Option(..., "--jd", help="Path to a job description text file, or raw JD text."),
    method: str = typer.Option("auto", "--method", help="Similarity backend: auto, embeddings, or tfidf."),
    out: Optional[Path] = typer.Option(None, "--out", "-o", help="Write match result JSON to a file."),
) -> None:
    """Evaluate a resume against a target job description."""
    jd_candidate = Path(jd)
    jd_text = jd_candidate.read_text(encoding="utf-8") if jd_candidate.exists() and jd_candidate.is_file() else jd

    parsed, result = match_resume_to_jd(resume_path, jd_text, similarity_method=method)

    if out is not None:
        bundle = {
            "candidate": parsed.contact.model_dump(),
            "match": result.model_dump(),
        }
        out.write_text(json.dumps(bundle, indent=2), encoding="utf-8")
        console.print(f"[green]Saved match result JSON to[/green] {out}")
        return

    table = Table(title=f"JD Match Report ({parsed.contact.full_name or resume_path.name})")
    table.add_column("Metric", style="bold cyan")
    table.add_column("Value")
    table.add_row("Overall Score", f"{result.overall_score:.1f} / 100")
    table.add_row("Skill Coverage", f"{result.skill_score:.1f} / 100")
    table.add_row("Semantic Fit", f"{result.semantic_score:.1f} / 100 ({result.similarity_method})")
    table.add_row("Experience Fit", f"{result.experience_score:.1f} / 100")
    table.add_row("Matched Skills", ", ".join(result.matched_skills) or "None")
    table.add_row("Missing Skills", ", ".join(result.missing_skills) or "None")
    console.print(table)
    console.print(result.summary)


@app.command()
def serve(
    host: str = typer.Option("127.0.0.1", "--host", help="Bind address."),
    port: int = typer.Option(8000, "--port", help="Port number."),
) -> None:
    """Start the local preview server."""
    _serve_health_preview(host, port)


if __name__ == "__main__":
    app()
