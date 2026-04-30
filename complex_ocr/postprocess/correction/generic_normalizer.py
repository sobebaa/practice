"""
postprocess/correction/generic_normalizer.py
===========================================
generic OCR text normalizer. no domain dictionaries, manual replacement tables or fuzzy semantic guessing
only
- latin/cyrillic homoglyph harmonization
- whitespace normalization
- repeated punctuation cleanup
"""

from __future__ import annotations

import re

from config import OCRConfig
from postprocess.correction.base import PostCorrectorBase


class GenericOCRNormalizer(PostCorrectorBase):
    _TOKEN_RE = re.compile(r"[A-Za-zА-Яа-яЁё]+")
    _MULTISPACE_RE = re.compile(r"\s{2,}")
    _REPEATED_DOTS_RE = re.compile(r"\.{2,}")
    _REPEATED_COMMAS_RE = re.compile(r",{2,}")
    _REPEATED_COLONS_RE = re.compile(r":{2,}")
    _REPEATED_SEMICOLONS_RE = re.compile(r";{2,}")
    _SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+([,.:;!?])")
    _MIXED_RE = re.compile(r"(?=.*[A-Za-z])(?=.*[А-Яа-яЁё])")

    _LAT_TO_CYR = str.maketrans({
        "A": "А", "a": "а",
        "B": "В",
        "C": "С", "c": "с",
        "E": "Е", "e": "е",
        "H": "Н",
        "K": "К", "k": "к",
        "M": "М", "m": "м",
        "O": "О", "o": "о",
        "P": "Р", "p": "р",
        "T": "Т",
        "X": "Х", "x": "х",
        "Y": "У", "y": "у",
    })

    _CYR_RE = re.compile(r"[А-Яа-яЁё]")
    _LAT_RE = re.compile(r"[A-Za-z]")

    def __init__(self, config: OCRConfig):
        self.config = config
        self.skip_if_conf_above = config.postcorrect_skip_if_conf_above

    def correct(self, text: str, ocr_confidence: float = 0.5) -> str:
        if not self.config.enable_postcorrect or not text:
            return text

        text = self._cleanup_text(text)

        if ocr_confidence > self.skip_if_conf_above:
            return text

        return self._TOKEN_RE.sub(self._normalize_token_match, text)

    def _normalize_token_match(self, match: re.Match) -> str:
        token = match.group(0)
        return self._normalize_token(token)

    def _normalize_token(self, token: str) -> str:
        if len(token) < 3:
            return token

        if not self._MIXED_RE.search(token):
            return token

        lat_count = len(self._LAT_RE.findall(token))
        cyr_count = len(self._CYR_RE.findall(token))

        if cyr_count >= lat_count:
            return token.translate(self._LAT_TO_CYR)

        return token

    def _cleanup_text(self, text: str) -> str:
        text = self._MULTISPACE_RE.sub(" ", text)
        text = self._REPEATED_DOTS_RE.sub(".", text)
        text = self._REPEATED_COMMAS_RE.sub(",", text)
        text = self._REPEATED_COLONS_RE.sub(":", text)
        text = self._REPEATED_SEMICOLONS_RE.sub(";", text)
        text = self._SPACE_BEFORE_PUNCT_RE.sub(r"\1", text)
        return text.strip()