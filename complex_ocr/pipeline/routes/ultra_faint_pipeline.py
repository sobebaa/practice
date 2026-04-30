"""
pipeline/routes/ultra_faint_pipeline.py
======================================
Surya-first route for very low-contrast/heavily faded pages

- use Surya as the primary engine for the hardest pages
- keep Tesseract as a fallback only
- avoid long unconditional chains of Tesseract passes
- keep post-correction and deduplication
"""

from __future__ import annotations

import logging
from typing import List

import cv2
import numpy as np

from classification.quality_estimator import TextQualityEvaluator
from config import OCRConfig
from domain.schemas import OCRBlock
from ocr.engines.surya_ocr import SuryaOCREngine
from ocr.engines.tesseract_ocr import TesseractOCREngine
from ocr.merger import deduplicate_lines
from postprocess.correction.base import PostCorrectorBase
from preprocessing.deskew import PageDeskewer

logger = logging.getLogger(__name__)


class UltraFaintPipeline:
    def __init__(
        self,
        config: OCRConfig,
        tesseract: TesseractOCREngine | None = None,
        surya: SuryaOCREngine | None = None,
        corrector: PostCorrectorBase | None = None,
    ):
        self.config = config
        self.tesseract = tesseract
        self.surya = surya
        self.corrector = corrector
        self.quality = TextQualityEvaluator()
        self.deskewer = PageDeskewer(enabled=True)

    def process(
        self,
        image: np.ndarray,
        page: int = 1,
    ) -> tuple[List[OCRBlock], bool]:
        prepared_base = self._prepare_base_image(image)

        best_blocks: List[OCRBlock] = []
        best_score = 0.0
        rescue_used = True

        if self.surya is not None:
            try:
                surya_blocks = self.surya.extract_text(prepared_base, page=page)
                surya_score = self.quality.score_blocks(surya_blocks)

                logger.info(
                    "ULTRA_FAINT page=%d | engine=surya | score=%.4f | blocks=%d",
                    page,
                    surya_score,
                    len(surya_blocks),
                )

                best_blocks = surya_blocks
                best_score = surya_score

                early_accept = float(
                    getattr(self.config, "ultra_faint_surya_accept_score", 0.62)
                )
                if surya_score >= early_accept:
                    best_blocks = self._finalize(best_blocks)
                    return best_blocks, rescue_used

            except Exception as exc:
                logger.warning(
                    "ULTRA_FAINT page=%d | Surya failed, falling back to Tesseract: %s",
                    page,
                    exc,
                )
        if self.tesseract is not None:
            for variant_name, prepared, psm in self._build_tesseract_candidates(prepared_base):
                try:
                    if variant_name == "clahe_line":
                        blocks = self.tesseract.extract_lines_line_level(
                            prepared,
                            page=page,
                        )
                    else:
                        blocks = self.tesseract.extract_lines(
                            prepared,
                            page=page,
                            psm=psm,
                        )

                    score = self.quality.score_blocks(blocks)

                    logger.info(
                        "ULTRA_FAINT page=%d | engine=tesseract | variant=%s | psm=%s | score=%.4f | blocks=%d",
                        page,
                        variant_name,
                        psm if variant_name != "clahe_line" else "line_level",
                        score,
                        len(blocks),
                    )

                    if score > best_score:
                        best_blocks = blocks
                        best_score = score

                    early_accept = float(
                        getattr(self.config, "ultra_faint_tesseract_accept_score", 0.60)
                    )
                    if score >= early_accept:
                        break

                except Exception as exc:
                    logger.warning(
                        "ULTRA_FAINT page=%d | Tesseract variant=%s failed: %s",
                        page,
                        variant_name,
                        exc,
                    )

        if not best_blocks:
            raise RuntimeError("UltraFaintPipeline could not extract any OCR blocks.")

        best_blocks = self._finalize(best_blocks)
        return best_blocks, rescue_used

    def _prepare_base_image(self, image: np.ndarray) -> np.ndarray:
        cropped = self._crop_margins(image)
        deskewed = self.deskewer.deskew(cropped)
        return self._upscale_if_needed(
            deskewed,
            scale=float(getattr(self.config, "ultra_faint_upscale", 1.7)),
            min_short_side=int(getattr(self.config, "ultra_faint_min_short_side", 1800)),
        )

    def _build_tesseract_candidates(
        self,
        image: np.ndarray,
    ) -> list[tuple[str, np.ndarray, int]]:

        from preprocessing.autocontrast import preprocess_autocontrast_clahe
        from preprocessing.faded import preprocess_faded_sauvola

        clahe_img = preprocess_autocontrast_clahe(image)
        sauvola_img = preprocess_faded_sauvola(image)

        return [
            ("faded_sauvola", sauvola_img, 4),
            ("clahe_line", clahe_img, 7),
        ]

    def _finalize(self, blocks: List[OCRBlock]) -> List[OCRBlock]:
        if self.corrector and getattr(self.config, "enable_postcorrect", False):
            for block in blocks:
                block.text = self.corrector.correct(block.text, block.confidence)

        blocks = deduplicate_lines(blocks)

        for idx, block in enumerate(blocks, start=1):
            block.reading_order = idx
            if block.preprocess_variant is None:
                block.preprocess_variant = "ultra_faint_best"

        return blocks

    @staticmethod
    def _crop_margins(image: np.ndarray, margin_ratio: float = 0.03) -> np.ndarray:
        h, w = image.shape[:2]
        mx = int(w * margin_ratio)
        my = int(h * margin_ratio)

        if mx * 2 >= w or my * 2 >= h:
            return image

        cropped = image[my:h - my, mx:w - mx]
        return cropped if cropped.size > 0 else image

    @staticmethod
    def _upscale_if_needed(
        image: np.ndarray,
        scale: float = 1.7,
        min_short_side: int = 1800,
    ) -> np.ndarray:
        h, w = image.shape[:2]
        short_side = min(h, w)

        if short_side >= min_short_side:
            return image

        new_w = int(round(w * scale))
        new_h = int(round(h * scale))

        return cv2.resize(
            image,
            (new_w, new_h),
            interpolation=cv2.INTER_CUBIC,
        )