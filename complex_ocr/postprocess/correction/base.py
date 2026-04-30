"""
postprocess/correction/base.py
===========================================
"""

from __future__ import annotations

from abc import ABC, abstractmethod


class PostCorrectorBase(ABC):
    @abstractmethod
    def correct(self, text: str, ocr_confidence: float = 0.5) -> str:
        ...