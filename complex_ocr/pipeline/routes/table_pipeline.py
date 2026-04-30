"""
pipeline/routes/table_pipeline.py
================================
simplified table/form route for production OCR

- Tesseract-first
- at most 2 OCR attempts
- keep one safe full-page pass for coverage
- keep one row-level rescue pass for cell/row readability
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
from ocr.merger import deduplicate_lines, offset_blocks
from postprocess.correction.base import PostCorrectorBase

logger = logging.getLogger(__name__)


class TablePipeline:
    TABLE_ACCEPT_SCORE = 0.76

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

    def process(
        self,
        image: np.ndarray,
        page: int = 1,
    ) -> tuple[List[OCRBlock], bool]:
        tess = self._require_tesseract()

        safe_img = self._prepare_safe_image(image)
        safe_blocks = tess.extract_lines(safe_img, page=page, psm=4)
        safe_blocks = self._filter_noise(safe_blocks, page_width=image.shape[1])
        safe_score = self.quality.score_blocks(safe_blocks)

        logger.info(
            "TABLE page=%d | pass=1 | variant=safe_full | score=%.4f | blocks=%d",
            page,
            safe_score,
            len(safe_blocks),
        )

        best_blocks = safe_blocks
        best_score = safe_score
        best_variant = "safe_full"
        rescue_used = False

        accept_score = float(
            getattr(self.config, "table_accept_score", self.TABLE_ACCEPT_SCORE)
        )
        if safe_score >= accept_score:
            logger.info(
                "TABLE page=%d | early_accept variant=%s | score=%.4f",
                page,
                best_variant,
                best_score,
            )
            best_blocks = self._finalize(best_blocks)
            return best_blocks, rescue_used

        row_img = self._prepare_row_image(image)

        candidate_blocks = self._ocr_table_rows(
            row_img,
            page=page,
            tag="row_clahe",
        )
        candidate_blocks = self._filter_noise(candidate_blocks, page_width=image.shape[1])
        candidate_score = self.quality.score_blocks(candidate_blocks)
        candidate_variant = "row_clahe"

        logger.info(
            "TABLE page=%d | pass=2 | variant=%s | score=%.4f | blocks=%d",
            page,
            candidate_variant,
            candidate_score,
            len(candidate_blocks),
        )
        min_improvement = float(
            getattr(self.config, "table_row_min_improvement", 0.12)
        )

        candidate_chars = sum(len((b.text or "").strip()) for b in candidate_blocks)
        safe_chars = sum(len((b.text or "").strip()) for b in safe_blocks)

        if (
            candidate_blocks
            and candidate_score > best_score + min_improvement
            and candidate_chars >= safe_chars * 0.95
        ):
            best_blocks = candidate_blocks
            best_score = candidate_score
            best_variant = candidate_variant
            rescue_used = True

        logger.info(
            "TABLE page=%d | selected=%s | best_score=%.4f | blocks=%d",
            page,
            best_variant,
            best_score,
            len(best_blocks),
        )

        best_blocks = self._finalize(best_blocks)
        return best_blocks, rescue_used

    def _prepare_safe_image(self, image: np.ndarray) -> np.ndarray:
        from preprocessing.clean import preprocess_clean
        return preprocess_clean(image)

    def _prepare_row_image(self, image: np.ndarray) -> np.ndarray:
        from preprocessing.autocontrast import preprocess_autocontrast_clahe
        return preprocess_autocontrast_clahe(image)

    def _ocr_table_rows(
        self,
        image: np.ndarray,
        page: int,
        tag: str,
    ) -> List[OCRBlock]:
        tess = self._require_tesseract()
        row_regions = self._detect_row_regions(image)

        if not row_regions:
            logger.info(
                "TABLE page=%d | no row regions detected, using full-page fallback",
                page,
            )
            blocks = tess.extract_lines(image, page=page, psm=4)
            for block in blocks:
                block.preprocess_variant = tag
            return blocks

        all_blocks: List[OCRBlock] = []

        for idx, (x1, y1, x2, y2) in enumerate(row_regions, start=1):
            crop = image[y1:y2, x1:x2]
            if crop is None or crop.size == 0:
                continue

            try:
                row_blocks = tess.extract_lines(crop, page=page, psm=7)
            except Exception as exc:
                logger.warning(
                    "TABLE page=%d | row=%d OCR failed: %s",
                    page,
                    idx,
                    exc,
                )
                continue

            row_blocks = offset_blocks(row_blocks, dx=x1, dy=y1)

            for block in row_blocks:
                block.preprocess_variant = tag

            all_blocks.extend(row_blocks)

        return all_blocks

    def _detect_row_regions(
        self,
        image: np.ndarray,
    ) -> list[tuple[int, int, int, int]]:
        gray = self._to_gray(image)

        bw = cv2.threshold(
            gray,
            0,
            255,
            cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU,
        )[1]

        h, w = bw.shape[:2]

        kernel = cv2.getStructuringElement(
            cv2.MORPH_RECT,
            (max(25, w // 35), 3),
        )
        merged = cv2.dilate(bw, kernel, iterations=1)

        contours, _ = cv2.findContours(
            merged,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )

        rows: list[tuple[int, int, int, int]] = []

        min_width_ratio = float(getattr(self.config, "table_row_min_width_ratio", 0.18))
        min_height = int(getattr(self.config, "table_row_min_height", 14))

        for cnt in contours:
            x, y, ww, hh = cv2.boundingRect(cnt)

            if ww < int(w * min_width_ratio):
                continue
            if hh < min_height:
                continue

            pad_x = int(getattr(self.config, "table_row_pad_x", 6))
            pad_y = int(getattr(self.config, "table_row_pad_y", 4))

            x1 = max(0, x - pad_x)
            y1 = max(0, y - pad_y)
            x2 = min(w, x + ww + pad_x)
            y2 = min(h, y + hh + pad_y)

            rows.append((x1, y1, x2, y2))

        rows.sort(key=lambda t: (t[1], t[0]))
        return rows
    
    def _ocr_table_text_blocks(
        self,
        image: np.ndarray,
        page: int,
        tag: str,
    ) -> List[OCRBlock]:
        tess = self._require_tesseract()
        regions = self._detect_text_block_regions(image)

        if not regions:
            return self._ocr_table_rows(image, page=page, tag=tag)

        all_blocks: List[OCRBlock] = []

        for idx, (x1, y1, x2, y2) in enumerate(regions, start=1):
            crop = image[y1:y2, x1:x2]
            if crop is None or crop.size == 0:
                continue

            try:
                blocks = tess.extract_lines(crop, page=page, psm=6)
            except Exception as exc:
                logger.warning(
                    "TABLE page=%d | text_block=%d OCR failed: %s",
                    page,
                    idx,
                    exc,
                )
                continue

            blocks = offset_blocks(blocks, dx=x1, dy=y1)

            for block in blocks:
                block.preprocess_variant = tag
                block.block_type = "table_text_block"

            all_blocks.extend(blocks)

        all_blocks.sort(
            key=lambda b: (
                b.bounding_box.y1 if b.bounding_box else 10**9,
                b.bounding_box.x1 if b.bounding_box else 10**9,
            )
        )

        return all_blocks

    def _detect_text_block_regions(
        self,
        image: np.ndarray,
    ) -> list[tuple[int, int, int, int]]:
        gray = self._to_gray(image)

        bw = cv2.threshold(
            gray,
            0,
            255,
            cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU,
        )[1]

        h, w = bw.shape[:2]

        kernel = cv2.getStructuringElement(
            cv2.MORPH_RECT,
            (max(35, w // 25), max(18, h // 120)),
        )

        merged = cv2.dilate(bw, kernel, iterations=2)

        contours, _ = cv2.findContours(
            merged,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )

        regions = []

        for cnt in contours:
            x, y, ww, hh = cv2.boundingRect(cnt)

            if ww < int(w * 0.08):
                continue
            if hh < 18:
                continue

            pad_x = 8
            pad_y = 6

            regions.append((
                max(0, x - pad_x),
                max(0, y - pad_y),
                min(w, x + ww + pad_x),
                min(h, y + hh + pad_y),
            ))

        regions.sort(key=lambda r: (r[1], r[0]))
        return regions

    def _filter_noise(
        self,
        blocks: List[OCRBlock],
        page_width: int,
    ) -> List[OCRBlock]:
        filtered: List[OCRBlock] = []

        min_text_len = int(getattr(self.config, "table_min_text_len", 2))
        min_conf = float(getattr(self.config, "table_min_confidence", 0.20))
        min_width = int(getattr(self.config, "table_min_box_width", 10))
        max_width_ratio = float(getattr(self.config, "table_max_box_width_ratio", 0.98))

        for block in blocks:
            text = (block.text or "").strip()
            if len(text) < min_text_len:
                continue

            if float(block.confidence) < min_conf:
                continue

            if block.bounding_box is not None:
                width = block.bounding_box.x2 - block.bounding_box.x1
                if width < min_width:
                    continue
                if width > int(page_width * max_width_ratio) and len(text) <= 3:
                    continue

            filtered.append(block)

        return filtered

    def _finalize(self, blocks: List[OCRBlock]) -> List[OCRBlock]:
        if self.corrector and getattr(self.config, "enable_postcorrect", False):
            for block in blocks:
                block.text = self.corrector.correct(block.text, block.confidence)

        blocks = deduplicate_lines(blocks)

        for idx, block in enumerate(blocks, start=1):
            block.reading_order = idx
            if block.preprocess_variant is None:
                block.preprocess_variant = "table_best"

        return blocks

    def _require_tesseract(self) -> TesseractOCREngine:
        if self.tesseract is None:
            raise RuntimeError("Tesseract is not initialized")
        return self.tesseract

    @staticmethod
    def _to_gray(image: np.ndarray) -> np.ndarray:
        if len(image.shape) == 3:
            return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        return image.copy()