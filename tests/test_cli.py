"""Tests for the resume-parser Typer CLI."""

from __future__ import annotations

import json
from pathlib import Path

from typer.testing import CliRunner

from resume_parser.cli import app

runner = CliRunner()


def test_cli_parse_outputs_json_and_writes_file(tmp_path: Path) -> None:
    resume_path = tmp_path / "sample.txt"
    resume_path.write_text(
        "Jordan Lee\njordan@example.com\n\nSKILLS\nPython, spaCy, FastAPI\n",
        encoding="utf-8",
    )
    out_path = tmp_path / "parsed.json"

    res_stdout = runner.invoke(app, ["parse", str(resume_path), "--compact"])
    assert res_stdout.exit_code == 0
    payload = json.loads(res_stdout.stdout)
    assert payload["contact"]["full_name"] == "Jordan Lee"

    res_file = runner.invoke(app, ["parse", str(resume_path), "--out", str(out_path)])
    assert res_file.exit_code == 0
    assert out_path.exists()
    saved = json.loads(out_path.read_text(encoding="utf-8"))
    assert saved["contact"]["email"] == "jordan@example.com"


def test_cli_match_writes_match_bundle(tmp_path: Path) -> None:
    resume_path = tmp_path / "sample.txt"
    resume_path.write_text(
        "Jordan Lee\njordan@example.com\n\nSKILLS\nPython, spaCy, FastAPI\n",
        encoding="utf-8",
    )
    jd_path = tmp_path / "jd.txt"
    jd_path.write_text("Looking for Python, spaCy, Docker", encoding="utf-8")
    out_path = tmp_path / "match.json"

    res = runner.invoke(
        app,
        ["match", str(resume_path), "--jd", str(jd_path), "--method", "tfidf", "--out", str(out_path)],
    )
    assert res.exit_code == 0
    bundle = json.loads(out_path.read_text(encoding="utf-8"))
    assert bundle["candidate"]["full_name"] == "Jordan Lee"
    assert "Docker" in bundle["match"]["missing_skills"]
    assert "Python" in bundle["match"]["matched_skills"]
