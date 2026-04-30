"""
doc_io/extractors/pdf_extractors.py
================================
if the document is extractable pdf
"""

from __future__ import annotations

import re
from typing import Any, List

import numpy as np
from pdf2image import convert_from_path
from pypdf import PdfReader

from config import OCRConfig


class PDFExtractor:
    _TOKEN_RE = re.compile(r"[A-Za-zА-Яа-яӘәҒғҚқҢңӨөҰұҮүҺһІіЁё]+")

    def __init__(self, config: OCRConfig):
        self.config = config

    def extract_embedded_text(self, file_path: str) -> List[str]:
        reader = PdfReader(file_path)
        pages: List[str] = []
        for page in reader.pages:
            try:
                pages.append((page.extract_text() or "").strip())
            except Exception:
                pages.append("")
        return pages

    def has_meaningful_text(self, pages_text: List[str]) -> bool:
        joined = "\n".join(pages_text).strip()

        if len(joined) < self.config.pdf_min_chars:
            return False

        alpha_chars = sum(1 for ch in joined if ch.isalpha())
        total_chars = max(len(joined), 1)
        if alpha_chars / total_chars < self.config.pdf_min_alpha_ratio:
            return False

        tokens = self._TOKEN_RE.findall(joined)
        if not tokens:
            return False

        avg_token_len = sum(len(t) for t in tokens) / len(tokens)
        if avg_token_len < self.config.pdf_min_avg_token_len:
            return False

        return True

    def render_pages(self, file_path: str) -> List[np.ndarray]:
        kwargs: dict[str, Any] = {"dpi": self.config.pdf_dpi}
        if self.config.poppler_path:
            kwargs["poppler_path"] = self.config.poppler_path

        images = convert_from_path(file_path, **kwargs)

        pages: List[np.ndarray] = []
        for img in images:
            # PIL RGB -> OpenCV BGR
            arr = np.array(img)
            if arr.ndim == 2:
                arr = np.stack([arr, arr, arr], axis=-1)
            pages.append(arr[:, :, ::-1].copy())

        return pages