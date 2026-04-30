"""
pipeline/page_analyzer.py
=========================
cheap OCR-free page analysis for production routing
analyzer decides only coarse page properties:
- contrast
- text density
- horizontal/vertical rule density
- likely table
- low contrast / ultra faint
- dense page hint for surya route
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from classification.quality_estimator import ContrastEstimator
from config import OCRConfig


@dataclass(slots=True)
class PageAnalysis:
    page: int
    effective_contrast: float
    center_contrast: float
    text_density: float
    horizontal_line_density: float
    vertical_line_density: float
    table_score: float
    is_low_contrast: bool
    is_ultra_faint: bool
    likely_table: bool
    likely_dense_text: bool


class PageAnalyzer:
    def __init__(self, config: OCRConfig):
        self.config = config
        self.contrast = ContrastEstimator()

    def analyze(self, image: np.ndarray, page: int = 1) -> PageAnalysis:
        from preprocessing.autocontrast import preprocess_autocontrast_clahe

        full_contrast = self.contrast.measure(image)
        center_contrast = self.contrast.measure_center(image)
        effective_contrast = min(full_contrast, center_contrast)

        raw_gray = self._to_gray(image)

        enhanced = preprocess_autocontrast_clahe(image)
        enhanced_gray = self._to_gray(enhanced)

        raw_text_density = self._estimate_text_density(raw_gray)
        enh_text_density = self._estimate_text_density(enhanced_gray)
        text_density = max(raw_text_density, enh_text_density)

        raw_h, raw_v = self._estimate_rule_line_density(raw_gray)
        enh_h, enh_v = self._estimate_rule_line_density(enhanced_gray)

        horizontal_line_density = max(raw_h, enh_h)
        vertical_line_density = max(raw_v, enh_v)

        table_score = self._estimate_table_score(
            text_density=text_density,
            horizontal_line_density=horizontal_line_density,
            vertical_line_density=vertical_line_density,
        )

        faded_thr = float(getattr(self.config, "faded_contrast_threshold", 0.18))
        ultra_faint_thr = float(getattr(self.config, "ultra_faint_contrast_threshold", 0.11))
        dense_text_thr = float(getattr(self.config, "dense_text_density_threshold", 0.09))
        table_score_thr = float(getattr(self.config, "table_score_threshold", 0.52))

        is_low_contrast = effective_contrast < faded_thr
        is_ultra_faint = effective_contrast < ultra_faint_thr

        likely_dense_text = self._is_likely_dense_text(
            text_density=text_density,
            horizontal_line_density=horizontal_line_density,
            vertical_line_density=vertical_line_density,
            threshold=dense_text_thr,
        )

        likely_table = self._is_likely_table(
            effective_contrast=effective_contrast,
            table_score=table_score,
            text_density=text_density,
            horizontal_line_density=horizontal_line_density,
            vertical_line_density=vertical_line_density,
            table_score_threshold=table_score_thr,
        )

        return PageAnalysis(
            page=page,
            effective_contrast=effective_contrast,
            center_contrast=center_contrast,
            text_density=text_density,
            horizontal_line_density=horizontal_line_density,
            vertical_line_density=vertical_line_density,
            table_score=table_score,
            is_low_contrast=is_low_contrast,
            is_ultra_faint=is_ultra_faint,
            likely_table=likely_table,
            likely_dense_text=likely_dense_text,
        )

    @staticmethod
    def _to_gray(image: np.ndarray) -> np.ndarray:
        if len(image.shape) == 3:
            return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        return image.copy()

    @staticmethod
    def _estimate_text_density(gray: np.ndarray) -> float:
        bw = cv2.threshold(
            gray,
            0,
            255,
            cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU,
        )[1]

        density = float(np.count_nonzero(bw)) / float(bw.size)
        return max(0.0, min(1.0, density))

    @staticmethod
    def _estimate_rule_line_density(gray: np.ndarray) -> tuple[float, float]:
        bw = cv2.threshold(
            gray,
            0,
            255,
            cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU,
        )[1]

        h, w = bw.shape[:2]

        h_kernel = cv2.getStructuringElement(
            cv2.MORPH_RECT,
            (max(20, w // 30), 1),
        )
        v_kernel = cv2.getStructuringElement(
            cv2.MORPH_RECT,
            (1, max(20, h // 30)),
        )

        h_lines = cv2.morphologyEx(bw, cv2.MORPH_OPEN, h_kernel)
        v_lines = cv2.morphologyEx(bw, cv2.MORPH_OPEN, v_kernel)

        h_density = float(np.count_nonzero(h_lines)) / float(bw.size)
        v_density = float(np.count_nonzero(v_lines)) / float(bw.size)

        return (
            max(0.0, min(1.0, h_density * 25.0)),
            max(0.0, min(1.0, v_density * 25.0)),
        )

    @staticmethod
    def _estimate_table_score(
        text_density: float,
        horizontal_line_density: float,
        vertical_line_density: float,
    ) -> float:
        h = horizontal_line_density
        v = vertical_line_density
    
        hv_joint = (h * v) ** 0.5
    
        score = 0.0
        score += 0.25 * h
        score += 0.30 * v
        score += 0.35 * hv_joint
        score += 0.10 * min(1.0, text_density * 2.0)
    
        return max(0.0, min(1.0, score))
    
    @staticmethod
    def _is_likely_dense_text(
        text_density: float,
        horizontal_line_density: float,
        vertical_line_density: float,
        threshold: float,
    ) -> bool:
        if text_density < threshold:
            return False

        if horizontal_line_density >= 0.14:
            return False

        if vertical_line_density >= 0.12:
            return False

        return True

    @staticmethod
    def _is_likely_table(
        effective_contrast: float,
        table_score: float,
        text_density: float,
        horizontal_line_density: float,
        vertical_line_density: float,
        table_score_threshold: float,
    ) -> bool:
        if table_score >= table_score_threshold:
            return True

        if (
            effective_contrast < 0.11
            and horizontal_line_density >= 0.16
            and text_density >= 0.05
        ):
            return True

        if (
            effective_contrast < 0.14
            and vertical_line_density >= 0.14
            and text_density >= 0.05
        ):
            return True

        return False