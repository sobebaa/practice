"""
doc_io/file_router.py
================================
defines the input file type: PDF, TIFF, image, text
"""

from __future__ import annotations

from pathlib import Path

class FileRouter:
    @staticmethod
    def detect_type(file_path: str) -> str:
        suffix = Path(file_path).suffix.lower()

        if suffix == ".pdf":
            return "pdf"
        if suffix in {".png", ".jpg", ".jpeg", ".bmp", ".webp"}:
            return "image"
        if suffix in {".tif", ".tiff"}:
            return "tiff"
        if suffix == ".txt":
            return "text"

        raise ValueError(f"Unsupported file type: {suffix!r}")

    @staticmethod
    def is_tiff(file_path: str) -> bool:
        return Path(file_path).suffix.lower() in {".tif", ".tiff"}