# Resume Parser & Job Description Matcher

A modular Hybrid NLP resume parser and job description matcher built from scratch in Python.

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe -m spacy download en_core_web_sm
```

## Usage

### Web UI & REST API
```powershell
.\.venv\Scripts\resume-parser.exe serve --host 127.0.0.1 --port 8000
```
Open `http://127.0.0.1:8000` 
### CLI
```powershell
.\.venv\Scripts\resume-parser.exe parse path\to\resume.pdf --out parsed.json
.\.venv\Scripts\resume-parser.exe match path\to\resume.pdf --jd path\to\job.txt
```

### Tests
```powershell
.\.venv\Scripts\python.exe -m pytest -v
```
