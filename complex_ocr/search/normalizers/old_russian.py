"""
search/normalizers/old_russian.py
===================================
old-Russian letter normalisation. this one is used ONLY for search indexing/matching. it does not overwrite the displayed OCR text
"""

from __future__ import annotations

_MAP: dict[str, str] = {
    "ѣ": "е",
    "і": "и",
    "ѳ": "ф",
    "ѵ": "и",
    "ъ": "",
}


def normalize(text: str) -> str:
    return "".join(_MAP.get(ch, ch) for ch in text.lower())


def has_old_russian(text: str) -> bool:
    return any(ch in _MAP for ch in text)
