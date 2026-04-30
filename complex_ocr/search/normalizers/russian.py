"""
search/normalizers/russian.py
================================
russian morphological normalisation via pymorphy3. falls back to the raw lowercased word if pymorphy3 is unavailable
"""

from __future__ import annotations


class RussianNormalizer:
    def __init__(self) -> None:
        self._morph = None
        self._tried = False

    def normalize(self, word: str) -> str:
        word = word.lower().strip()
        if not word:
            return word
        if not self._tried:
            self._tried = True
            try:
                import pymorphy3
                self._morph = pymorphy3.MorphAnalyzer()
            except ImportError:
                pass
        if self._morph is None:
            return word
        parsed = self._morph.parse(word)
        return parsed[0].normal_form if parsed else word
