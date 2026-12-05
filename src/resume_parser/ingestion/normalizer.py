"""Text normalization utilities for extracted resume content."""

from __future__ import annotations

import re
import unicodedata

_LIGATURES = {
    "\ufb00": "ff",
    "\ufb01": "fi",
    "\ufb02": "fl",
    "\ufb03": "ffi",
    "\ufb04": "ffl",
    "\ufb05": "ft",
    "\ufb06": "st",
}

_CHAR_REPLACEMENTS = {
    "\u00a0": " ",  # non-breaking space
    "\u200b": "",   # zero-width space
    "\u200c": "",   # zero-width non-joiner
    "\u200d": "",   # zero-width joiner
    "\ufeff": "",   # BOM
    "\u00ad": "",   # soft hyphen
    "\u2018": "'",
    "\u2019": "'",
    "\u201a": "'",
    "\u201c": '"',
    "\u201d": '"',
    "\u201e": '"',
    "\u2013": "-",  # en-dash
    "\u2014": "-",  # em-dash
    "\u2212": "-",  # minus sign
}

_BULLET_PREFIX_RE = re.compile(
    r"^[ \t]*[\u00b7\u2022\u2023\u25e6\u2043\u2219\u25aa\u25ab\u25cf\u25cb\u25a0\u27a2\uf0b7\uf0d8\*][ \t]*"
)
_INLINE_WHITESPACE_RE = re.compile(r"[ \t]{2,}")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
_HYPHEN_BREAK_RE = re.compile(r"([A-Za-z]{2,})-\n([a-z]{2,})")


def normalize_line_text(text: str) -> str:
    """Normalize a single extracted line while preserving bullet structure."""
    if not text:
        return ""

    out = unicodedata.normalize("NFKC", text)
    for lig, replacement in _LIGATURES.items():
        out = out.replace(lig, replacement)
    for src, dst in _CHAR_REPLACEMENTS.items():
        out = out.replace(src, dst)

    out = _BULLET_PREFIX_RE.sub("- ", out)
    out = _INLINE_WHITESPACE_RE.sub(" ", out)
    return out.strip()


def normalize_document_text(text: str) -> str:
    """Normalize full document text: line endings, ligatures, bullets, and blank lines."""
    if not text:
        return ""

    unified = text.replace("\r\n", "\n").replace("\r", "\n")
    unified = _HYPHEN_BREAK_RE.sub(r"\1\2", unified)

    normalized_lines = [normalize_line_text(line) for line in unified.split("\n")]
    joined = "\n".join(normalized_lines)
    joined = _MULTI_NEWLINE_RE.sub("\n\n", joined)
    return joined.strip()
