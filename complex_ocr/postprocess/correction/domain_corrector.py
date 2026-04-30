"""
postprocess/correction/domain_corrector.py
===========================================
domain-aware post-corrector
1. manual_replacements - small, domain-specific override table (kept small)
2. domain_words lexicon - fuzzy match only when confidence is low
3. high-confidence OCR tokens are left untouched
4. Language-aware: skips correction for tokens that look already correct
"""

from __future__ import annotations

import re

from rapidfuzz import fuzz, process

from config import OCRConfig
from postprocess.correction.base import PostCorrectorBase


class DomainCorrector(PostCorrectorBase):
    def __init__(self, config: OCRConfig):
        self.config = config
        self.fuzzy_threshold      = config.postcorrect_fuzzy_threshold
        self.skip_if_conf_above   = config.postcorrect_skip_if_conf_above

        # Manual override table (keep SMALL - only clear domain errors)
        self.manual_replacements: dict[str, str] = {
            "казакстан":      "Қазақстан",
            "казахстан":      "Қазақстан",
            "респубика":      "республика",
            "респуьлика":     "республика",
            "республка":      "республика",
            "улттык":         "ұлттық",
            "улттыкы":        "ұлттық",
            "мемлекетттк":    "мемлекеттік",
            "мемлекттик":     "мемлекеттік",
            "архивин":        "архивінің",
            "акпарат":        "ақпарат",
            "акпараттык":     "ақпараттық",
            "кужаты":         "құжаты",
            "кужат":          "құжат",
            "катысты":        "қатысты",
            "енгизу":         "енгізу",
            "стажировкй":     "стажировки",
            "сеста":          "с места",
            "характерстика":  "характеристика",
            "практнки":       "практики",
            "вовлеченностн":  "вовлеченности",
            "министрлгі":     "министрлігі",
            "когамы":         "қоғамы",
            "цифрлык":        "цифрлық",
            "комитети":       "комитеті",
        }

        # Domain word lexicon (used for fuzzy matching)
        self.domain_words: set[str] = {
            "Қазақстан", "Республикасы", "ұлттық", "ақпарат", "ақпараттық",
            "архів", "архивінің", "құжат", "облысы", "министрлігі", "тарихи",
            "мәлімет", "республика", "қатысты", "форматтағы", "физикалық",
            "тасымалдау", "оптикалық", "аудиовизуалды", "материалдары",
            "стажировки", "характеристика", "практики", "студент", "высокий",
            "уровень", "вовлеченности", "самостоятельность", "республикасы",
            "цифрлық", "құрылғылар", "сақтау", "қазіргі", "нарықта",
            "ұлттық", "ақпараттық", "технологиялар", "акционерлік", "қоғамы",
            "қазақстан", "жасанды", "интеллект", "даму", "телекоммуникациялар",
            "комитеті", "мемлекеттік",
        }

        self._domain_lower: list[str] = [w.lower() for w in self.domain_words]
        self._token_re = re.compile(
            r"[A-Za-zА-Яа-яӘәҒғҚқҢңӨөҰұҮүҺһІіЁё]+"
        )
        self._bad_re = re.compile(
            r"[^0-9A-Za-zА-Яа-яӘәҒғҚқҢңӨөҰұҮүҺһІіЁё\s]"
        )

    def correct(self, text: str, ocr_confidence: float = 0.5) -> str:
        if not self.config.enable_postcorrect or not text:
            return text

        def repl(match: re.Match) -> str:
            return self._correct_token(match.group(0), ocr_confidence)

        return self._token_re.sub(repl, text)

    # token-level logic

    def _correct_token(self, token: str, ocr_confidence: float) -> str:
        low = token.lower()

        if low in self.manual_replacements:
            return self._preserve_case(token, self.manual_replacements[low])

        if low in self._domain_lower:
            return token

        if ocr_confidence > self.skip_if_conf_above and not self._looks_broken(token):
            return token

        if self._looks_broken(token) or ocr_confidence < 0.6:
            match = process.extractOne(
                low,
                self._domain_lower,
                scorer=fuzz.ratio,
                score_cutoff=self.fuzzy_threshold,
            )
            if match:
                best_low = match[0]
                for w in self.domain_words:
                    if w.lower() == best_low:
                        return self._preserve_case(token, w)

        return token

    def _looks_broken(self, token: str) -> bool:
        if len(token) < 3:
            return False
        bad = len(self._bad_re.findall(token))
        return bad / max(len(token), 1) > 0.15

    @staticmethod
    def _preserve_case(src: str, dst: str) -> str:
        if src.isupper():
            return dst.upper()
        if src[:1].isupper():
            return dst[:1].upper() + dst[1:]
        return dst
