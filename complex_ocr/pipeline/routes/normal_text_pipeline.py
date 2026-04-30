"""
pipeline/routes/normal_text_pipeline.py
======================================
simplified normal-text route for readable printed pages

- Tesseract-first
- at most 2 OCR attempts
- early exit when score is already good
"""

from __future__ import annotations

import logging
from typing import List

import cv2
import numpy as np

from classification.quality_estimator import TextQualityEvaluator
from config import OCRConfig
from domain.schemas import OCRBlock
from ocr.engines.tesseract_ocr import TesseractOCREngine
from ocr.merger import deduplicate_lines
from postprocess.correction.base import PostCorrectorBase
from preprocessing.deskew import PageDeskewer

logger = logging.getLogger(__name__)


class NormalTextPipeline:
    NORMAL_ACCEPT_SCORE = 0.82

    def __init__(
        self,
        config: OCRConfig,
        tesseract: TesseractOCREngine | None = None,
        corrector: PostCorrectorBase | None = None
    ):
        self.config = config
        self.tesseract = tesseract
        self.corrector = corrector
        self.quality = TextQualityEvaluator()
        self.deskewer = PageDeskewer(enabled=True)

    def process(
        self,
        image: np.ndarray,
        page: int = 1,
    ) -> tuple[List[OCRBlock], bool]:

        tess = self._require_tesseract()

        prepared_base = self._prepare_base_image(image)

        best_blocks: List[OCRBlock] = []
        best_score = 0.0
        best_variant = "none"
        rescue_used = False

        candidates = self._build_candidates(prepared_base)

        for idx, (variant_name, prepared, mode, psm) in enumerate(candidates, start=1):
            try:
                if mode == "line_level":
                    blocks = tess.extract_lines_line_level(
                        prepared,
                        page=page,
                    )
                else:
                    blocks = tess.extract_lines(
                        prepared,
                        page=page,
                        psm=psm,
                    )

                score = self.quality.score_blocks(blocks)

                logger.info(
                    "NORMAL page=%d | pass=%d | variant=%s | mode=%s | psm=%s | score=%.4f | blocks=%d",
                    page,
                    idx,
                    variant_name,
                    mode,
                    psm if mode != "line_level" else "line_level",
                    score,
                    len(blocks),
                )

                if score > best_score:
                    best_blocks = blocks
                    best_score = score
                    best_variant = variant_name
                    rescue_used = idx > 1

                accept_score = float(
                    getattr(self.config, "normal_accept_score", self.NORMAL_ACCEPT_SCORE)
                )
                if score >= accept_score:
                    logger.info(
                        "NORMAL page=%d | early_accept variant=%s | score=%.4f",
                        page,
                        variant_name,
                        score,
                    )
                    break

            except Exception as exc:
                logger.warning(
                    "NORMAL page=%d | variant=%s failed: %s",
                    page,
                    variant_name,
                    exc,
                )

        if not best_blocks:
            raise RuntimeError("NormalTextPipeline could not extract any OCR blocks.")

        logger.info(
            "NORMAL page=%d | selected=%s | best_score=%.4f | blocks=%d",
            page,
            best_variant,
            best_score,
            len(best_blocks),
        )

        best_blocks = self._finalize(best_blocks)
        return best_blocks, rescue_used

    def _prepare_base_image(self, image: np.ndarray) -> np.ndarray:
        deskewed = self.deskewer.deskew(image)
        return self._upscale_if_needed(
            deskewed,
            scale=float(getattr(self.config, "normal_text_upscale", 1.15)),
            min_short_side=int(getattr(self.config, "normal_text_min_short_side", 1300)),
        )

    def _build_candidates(self, image: np.ndarray):
        from preprocessing.autocontrast import preprocess_autocontrast_clahe
        from preprocessing.clean import preprocess_clean
        from preprocessing.typewritten import preprocess_typewritten_soft
        from preprocessing.faded import preprocess_faded

        return [
            ("typewritten_soft", preprocess_typewritten_soft(image), "full_page", 6),
            ("typewritten_soft_psm4", preprocess_typewritten_soft(image), "full_page", 4),
            ("clean_full", preprocess_clean(image), "full_page", 6),
            ("clahe_full", preprocess_autocontrast_clahe(image), "full_page", 4),
            ("faded_full", preprocess_faded(image), "full_page", 6),
        ]
    
    def _finalize(self, blocks: List[OCRBlock]) -> List[OCRBlock]:
        if self.corrector and getattr(self.config, "enable_postcorrect", False):
            for block in blocks:
                block.text = self.corrector.correct(block.text, block.confidence)

        for idx, block in enumerate(blocks, start=1):
            block.reading_order = idx
            if block.preprocess_variant is None:
                block.preprocess_variant = "normal_text_best"

        return blocks

    def _require_tesseract(self) -> TesseractOCREngine:
        if self.tesseract is None:
            raise RuntimeError("Tesseract is not initialized")
        return self.tesseract

    @staticmethod
    def _upscale_if_needed(
        image: np.ndarray,
        scale: float = 1.15,
        min_short_side: int = 1300,
    ) -> np.ndarray:
        h, w = image.shape[:2]
        short_side = min(h, w)

        if short_side >= min_short_side:
            return image

        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))

        return cv2.resize(
            image,
            (new_w, new_h),
            interpolation=cv2.INTER_CUBIC,
        )