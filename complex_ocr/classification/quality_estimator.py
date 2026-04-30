"""
classification/quality_estimator.py
================================
strict OCR quality estimator for weak russian/cyrillic documents
- mixed latin with cyrillic garbage must score low
- one letter or broken tokens must score low
- confidence alone must not dominate
- long garbage lines must not inflate page score too much
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, List

import cv2
import numpy as np

if TYPE_CHECKING:
    from domain.schemas import OCRBlock


class ContrastEstimator:
    DEFAULT_THRESHOLD = 0.18

    def measure(self, image: np.ndarray) -> float:
        gray = (
            cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            if len(image.shape) == 3
            else image.copy()
        )
        norm = gray.astype(np.float32) / 255.0
        return float(np.sqrt(np.mean((norm - norm.mean()) ** 2)))

    def measure_center(self, image: np.ndarray, crop_ratio: float = 0.70) -> float:
        gray = (
            cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            if len(image.shape) == 3
            else image.copy()
        )
        h, w = gray.shape[:2]
        ch = max(1, int(h * crop_ratio))
        cw = max(1, int(w * crop_ratio))
        y1 = max(0, (h - ch) // 2)
        x1 = max(0, (w - cw) // 2)
        crop = gray[y1:y1 + ch, x1:x1 + cw]
        norm = crop.astype(np.float32) / 255.0
        return float(np.sqrt(np.mean((norm - norm.mean()) ** 2)))

    def is_faded(self, image: np.ndarray, threshold: float | None = None) -> bool:
        t = threshold if threshold is not None else self.DEFAULT_THRESHOLD
        return min(self.measure(image), self.measure_center(image)) < t

    def classify(self, image: np.ndarray, threshold: float | None = None) -> str:
        return "faded" if self.is_faded(image, threshold) else "good"


class TextQualityEvaluator:
    _ALPHA = "A-Za-zА-Яа-яӘәҒғҚқҢңӨөҰұҮүҺһІіЁёѢѣѲѳѴѵ"
    _CYR   = "А-Яа-яӘәҒғҚқҢңӨөҰұҮүҺһІіЁёѢѣѲѳѴѵ"
    _LAT   = "A-Za-z"

    TOKEN_RE          = re.compile(rf"[{_ALPHA}]+")
    CYR_RE            = re.compile(rf"[{_CYR}]")
    LAT_RE            = re.compile(rf"[{_LAT}]")
    LETTER_RE         = re.compile(rf"[{_ALPHA}]")
    BAD_CHARS_RE      = re.compile(rf"[^0-9{_ALPHA}\s\.,;:!\?\-–—()\"'«»/№]+")
    DIGIT_ALPHA_MIX_RE = re.compile(rf"(?:(?<=\w)\d(?=[{_ALPHA}])|(?<=[{_ALPHA}])\d(?=\w))")
    REPEATED_PUNCT_RE = re.compile(r"[.,;:!?]{2,}")
    MANY_SPACES_RE    = re.compile(r"\s{3,}")
    CYR_VOWELS_RE     = re.compile(r"[аеёиоуыэюяАЕЁИОУЫЭЮЯәіөүұӘІӨҮҰ]")

    HTML_TAG_RE = re.compile(r"<[a-zA-Z/][^>]{0,40}>")

    def score_line(self, text: str, confidence: float) -> float:
        text = (text or "").strip()
        if not text:
            return 0.0

        if self.HTML_TAG_RE.search(text):
            return 0.0

        tokens = self.TOKEN_RE.findall(text)
        if not tokens:
            return 0.0

        letters      = len(self.LETTER_RE.findall(text))
        cyr_count    = len(self.CYR_RE.findall(text))
        lat_count    = len(self.LAT_RE.findall(text))
        total_letters = cyr_count + lat_count

        alpha_ratio  = letters / max(len(text), 1)
        bad_chars    = len(self.BAD_CHARS_RE.findall(text))
        bad_ratio    = bad_chars / max(len(text), 1)

        digit_alpha_mix     = len(self.DIGIT_ALPHA_MIX_RE.findall(text))
        digit_alpha_penalty = min(0.18, digit_alpha_mix * 0.04)

        short_1_ratio = sum(1 for t in tokens if len(t) == 1) / max(len(tokens), 1)
        short_2_ratio = sum(1 for t in tokens if len(t) <= 2) / max(len(tokens), 1)

        mixed_script_tokens = 0
        no_vowel_tokens     = 0
        weird_case_tokens   = 0

        for token in tokens:
            has_cyr = bool(self.CYR_RE.search(token))
            has_lat = bool(self.LAT_RE.search(token))

            if has_cyr and has_lat:
                mixed_script_tokens += 1

            if len(token) >= 4 and has_cyr and not self.CYR_VOWELS_RE.search(token):
                no_vowel_tokens += 1

            if len(token) >= 10 and self._mixed_case_inside(token):
                weird_case_tokens += 1

        mixed_token_ratio = mixed_script_tokens / max(len(tokens), 1)
        no_vowel_ratio    = no_vowel_tokens    / max(len(tokens), 1)
        weird_case_ratio  = weird_case_tokens  / max(len(tokens), 1)

        repeated_punct_penalty = 0.08 if self.REPEATED_PUNCT_RE.search(text) else 0.0
        many_spaces_penalty    = 0.05 if self.MANY_SPACES_RE.search(text)    else 0.0

        avg_token_len = sum(len(t) for t in tokens) / len(tokens)

        script_penalty = 0.0
        if total_letters > 0:
            dominant_cyr = cyr_count > lat_count * 1.5
            dominant_lat = lat_count > cyr_count * 1.5

            if dominant_cyr and lat_count > 0:
                script_penalty += min(0.40, (lat_count / total_letters) * 1.15)
            elif dominant_lat and cyr_count > 0:
                script_penalty += min(0.25, (cyr_count / total_letters) * 0.80)
            else:
                smaller = min(cyr_count, lat_count)
                larger  = max(cyr_count, lat_count)
                if larger > 0 and smaller / larger > 0.08:
                    script_penalty += min(0.32, (smaller / total_letters) * 1.00)

        score  = 0.42 * float(confidence)
        score += 0.18 * alpha_ratio

        if 4 <= avg_token_len <= 10:
            score += 0.05
        elif avg_token_len < 2.5:
            score -= 0.08

        if cyr_count > 0 and lat_count == 0:
            score += 0.04

        score -= bad_ratio            * 2.2
        score -= short_1_ratio        * 0.35
        score -= short_2_ratio        * 0.22
        score -= mixed_token_ratio    * 0.42
        score -= no_vowel_ratio       * 0.18
        score -= weird_case_ratio     * 0.25
        score -= script_penalty
        score -= digit_alpha_penalty
        score -= repeated_punct_penalty
        score -= many_spaces_penalty

        return max(0.0, min(1.0, score))

    def score_blocks(self, blocks: "List[OCRBlock]") -> float:
        if not blocks:
            return 0.0

        line_scores:    list[float] = []
        weighted_total = 0.0
        total_weight   = 0.0

        for block in blocks:
            text = (block.text or "").strip()
            if not text:
                continue

            score = self.score_line(text, block.confidence)
            line_scores.append(score)

            weight = max(1.0, min(len(text), 40))
            weighted_total += score * weight
            total_weight   += weight

        if not line_scores or total_weight == 0:
            return 0.0

        weighted_mean = weighted_total / total_weight
        median_score  = sorted(line_scores)[len(line_scores) // 2]

        return max(0.0, min(1.0, weighted_mean * 0.65 + median_score * 0.35))

    @staticmethod
    def _mixed_case_inside(token: str) -> bool:
        inner = token[1:-1]
        return bool(re.search(r"[A-Z]", inner) or re.search(r"[А-ЯЁ]", inner))