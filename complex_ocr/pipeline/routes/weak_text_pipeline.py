"""
pipeline/routes/weak_text_pipeline.py
"""

from __future__ import annotations

import logging
from typing import Callable, List, Optional, Tuple

import cv2
import numpy as np

from classification.quality_estimator import TextQualityEvaluator
from config import OCRConfig
from domain.schemas import OCRBlock
from ocr.engines.tesseract_ocr import TesseractOCREngine
from postprocess.correction.base import PostCorrectorBase

logger = logging.getLogger(__name__)

PrepFn = Callable[[np.ndarray], np.ndarray]
SingleCandidate = Tuple[str, np.ndarray, str, int]
ColumnCandidate = Tuple[str, PrepFn, int]


def _to_uint8_bgr(image: np.ndarray) -> np.ndarray:
    if image is None or image.size == 0:
        raise ValueError("Empty image passed to _to_uint8_bgr")

    if image.dtype == np.uint16:
        image = (image / 256).astype(np.uint8)
    elif image.dtype not in (np.uint8,):
        image = np.clip(image, 0, 255).astype(np.uint8)

    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    elif image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    elif image.shape[2] == 1:
        image = cv2.cvtColor(image[..., 0], cv2.COLOR_GRAY2BGR)

    return image


class WeakTextPipeline:
    WEAK_ACCEPT_SCORE = 0.78
    BODY_MARGIN = 40
    COLUMN_GUTTER_THRESHOLD = 0.60

    def __init__(
        self,
        config: OCRConfig,
        tesseract: Optional[TesseractOCREngine] = None,
        corrector: Optional[PostCorrectorBase] = None,
    ) -> None:
        self.config = config
        self.tesseract = tesseract
        self.corrector = corrector
        self.quality = TextQualityEvaluator()

    def process(
        self,
        image: np.ndarray,
        page: int = 1,
    ) -> Tuple[List[OCRBlock], bool]:
        tess = self._require_tesseract()

        try:
            image = _to_uint8_bgr(image)
        except Exception as exc:
            logger.error("WeakTextPipeline page=%d: image normalisation failed: %s", page, exc)
            return [], False

        prepared_base = self._prepare_base_image(image)
        return self._process_single_image(prepared_base, page, tess)

    def _process_single_image(
        self,
        image: np.ndarray,
        page: int,
        tess: TesseractOCREngine,
    ) -> Tuple[List[OCRBlock], bool]:
        try:
            candidates: List[SingleCandidate] = self._build_candidates(image)
        except Exception as exc:
            logger.error(
                "WeakTextPipeline page=%d: _build_candidates failed: %s", page, exc
            )
            candidates = []

        candidates.append(("raw_otsu", self._raw_otsu(image), "full_page", 6))

        best_blocks: List[OCRBlock] = []
        best_score = 0.0
        best_rank = -1.0
        best_variant = "none"
        rescue_used = False
        accept_score = float(getattr(self.config, "weak_accept_score", self.WEAK_ACCEPT_SCORE))

        for idx, (variant_name, prepared, mode, psm) in enumerate(candidates, start=1):
            if prepared is None or prepared.size == 0:
                logger.warning("WeakTextPipeline page=%d | variant=%s produced empty image, skipping",
                               page, variant_name)
                continue

            try:
                if mode == "line_level":
                    blocks = tess.extract_lines_line_level(prepared, page=page)
                else:
                    blocks = tess.extract_lines(prepared, page=page, psm=psm)

                if not blocks:
                    logger.warning("WeakTextPipeline page=%d | variant=%s returned no blocks",
                                   page, variant_name)
                    continue

                score = self.quality.score_blocks(blocks)
                rank = self._rank_result(blocks, score)
                char_count = sum(len((b.text or "").strip()) for b in blocks)

                logger.info(
                    "WEAK page=%d | pass=%d | variant=%s | mode=%s | psm=%s | "
                    "score=%.4f | rank=%.4f | chars=%d | blocks=%d",
                    page, idx, variant_name, mode,
                    psm if mode != "line_level" else "line_level",
                    score, rank, char_count, len(blocks),
                )

                if rank > best_rank:
                    best_blocks = blocks
                    best_score = score
                    best_rank = rank
                    best_variant = variant_name
                    rescue_used = idx > 1

                if score >= accept_score and len(blocks) >= 10 and char_count >= 900:
                    logger.info(
                        "WEAK page=%d | early_accept variant=%s | score=%.4f | rank=%.4f | chars=%d",
                        page, variant_name, score, rank, char_count,
                    )
                    break

            except Exception as exc:
                logger.warning(
                    "WEAK page=%d | variant=%s failed: %s",
                    page, variant_name, exc,
                )

        if not best_blocks:
            logger.error(
                "WEAK page=%d | all %d candidates failed or returned no blocks",
                page, len(candidates),
            )
            return [], False

        logger.info(
            "WEAK page=%d | selected=%s | best_score=%.4f | best_rank=%.4f | blocks=%d",
            page, best_variant, best_score, best_rank, len(best_blocks),
        )
        return self._finalize(best_blocks), rescue_used

    @staticmethod
    def _raw_otsu(image: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return binary
    
    def _build_candidates(self, image: np.ndarray) -> List[SingleCandidate]:
        from preprocessing.autocontrast import preprocess_autocontrast_clahe
        from preprocessing.faded import preprocess_faded, preprocess_faded_sauvola
        from preprocessing.typewritten import (
            preprocess_typewritten_ultrasoft,
            preprocess_typewritten_soft,
            preprocess_typewritten_stroke,
        )
    
        candidates = []
    
        def _safe(name, fn, mode, psm):
            try:
                result = fn(image)
                if result is not None and result.size > 0:
                    candidates.append((name, result, mode, psm))
            except Exception as exc:
                logger.warning("Candidate %s preprocessing failed: %s", name, exc)
    
        _safe("typewritten_ultrasoft", preprocess_typewritten_ultrasoft, "full_page", 6)
        _safe("typewritten_soft",      preprocess_typewritten_soft,      "full_page", 6)
        _safe("typewritten_soft_psm4", preprocess_typewritten_soft,      "full_page", 4)
        _safe("faded",                 preprocess_faded,                 "full_page", 6)
        _safe("clahe_full",            preprocess_autocontrast_clahe,    "full_page", 6)
        _safe("typewritten_stroke",    preprocess_typewritten_stroke,    "full_page", 6)
        _safe("faded_sauvola",         preprocess_faded_sauvola,         "full_page", 6)
    
        _safe("clahe_line",            preprocess_autocontrast_clahe,    "line_level", 7)
    
        return candidates

    def _column_candidate_fns(self) -> List[ColumnCandidate]:
        from preprocessing.faded import preprocess_faded_sauvola
        from preprocessing.typewritten import preprocess_typewritten_soft
        from preprocessing.autocontrast import preprocess_autocontrast_clahe

        return [
            ("typewritten_soft", preprocess_typewritten_soft, 6),
            ("clahe_col",        preprocess_autocontrast_clahe, 6),
            ("faded_sauvola",    preprocess_faded_sauvola, 6),
        ]

    def _rank_result(self, blocks: List[OCRBlock], score: float) -> float:
        char_count  = sum(len((b.text or "").strip()) for b in blocks)
        block_count = len(blocks)
        coverage_bonus = min(char_count  / 1800.0, 0.35)
        block_bonus    = min(block_count / 28.0,   0.15)
        short_penalty  = 0.0
        if char_count  < 500: short_penalty += 0.25
        if block_count < 8:   short_penalty += 0.15
        return float(score) + coverage_bonus + block_bonus - short_penalty

    def _finalize(self, blocks: List[OCRBlock]) -> List[OCRBlock]:
        if self.corrector and getattr(self.config, "enable_postcorrect", False):
            for block in blocks:
                block.text = self.corrector.correct(block.text, block.confidence)
        for idx, block in enumerate(blocks, start=1):
            block.reading_order = idx
            if getattr(block, "preprocess_variant", None) is None:
                block.preprocess_variant = "weak_text_best"
        return blocks

    def _prepare_base_image(self, image: np.ndarray) -> np.ndarray:
        return self._upscale_if_needed(
            image,
            scale=float(getattr(self.config, "weak_text_upscale", 1.35)),
            min_short_side=int(getattr(self.config, "weak_text_min_short_side", 1500)),
        )

    def _crop_body_region(self, image: np.ndarray) -> np.ndarray:
        h, w   = image.shape[:2]
        margin = int(getattr(self.config, "weak_body_margin", self.BODY_MARGIN))
        x1, y1 = max(0, margin), max(0, margin)
        x2, y2 = max(x1 + 1, w - margin), max(y1 + 1, h - margin)
        cropped = image[y1:y2, x1:x2]
        return cropped if cropped.size > 0 else image

    @staticmethod
    def _upscale_if_needed(
        image: np.ndarray,
        scale: float = 1.35,
        min_short_side: int = 1500,
    ) -> np.ndarray:
        h, w = image.shape[:2]
        if min(h, w) >= min_short_side:
            return image
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        return cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_CUBIC)

    def _require_tesseract(self) -> TesseractOCREngine:
        if self.tesseract is None:
            raise RuntimeError("Tesseract is not initialized")
        return self.tesseract