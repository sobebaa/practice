"""
search/normalizers/english.py
================================
english stemming via NLTK SnowballStemmer. falls back to lowercase if NLTK is unavailable
"""

from __future__ import annotations


class EnglishNormalizer:
    def __init__(self) -> None:
        self._stemmer = None
        self._tried = False

    def normalize(self, word: str) -> str:
        word = word.lower().strip()
        if not word:
            return word
        if not self._tried:
            self._tried = True
            try:
                from nltk.stem import SnowballStemmer
                self._stemmer = SnowballStemmer("english")
            except ImportError:
                pass
        if self._stemmer is None:
            return word
        return self._stemmer.stem(word)
