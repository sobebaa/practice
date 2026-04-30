"""
ocr/engines/surya_ocr.py
========================
Surya OCR engine wrapper with debug logging and speed optimizations.

"""

from __future__ import annotations

import logging
from typing import Any, List, Optional, Sequence

import cv2
import numpy as np

from config import OCRConfig
from domain.schemas import BoundingBox, OCRBlock

logger = logging.getLogger(__name__)

_SURYA_LANG_CANDIDATES = [
    ["ru"],
    ["ru", "kk"],
    ["en"],
]


class SuryaOCREngine:
    def __init__(self, config: OCRConfig):
        self.config = config
        self._det_model = None
        self._det_processor = None
        self._rec_model = None
        self._rec_processor = None
        self._loaded = False

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return

        logger.info("Loading Surya OCR models...")

        try:
            from surya.model.detection.segformer import (
                load_model as load_det_model,
                load_processor as load_det_processor,
            )
            from surya.model.recognition.model import (
                load_model as load_rec_model,
            )
            from surya.model.recognition.processor import (
                load_processor as load_rec_processor,
            )
        except ImportError as exc:
            raise RuntimeError(
                "surya-ocr is not installed or uses incompatible import paths. "
                "Check installed version with: pip show surya-ocr"
            ) from exc

        import torch
        from typing import cast

        device = torch.device(
            "cuda" if getattr(self.config, "use_gpu", False) else "cpu"
        )

        self._det_model = load_det_model()
        self._det_processor = load_det_processor()
        self._rec_model = load_rec_model()
        self._rec_processor = load_rec_processor()

        for model in (self._det_model, self._rec_model):
            if hasattr(model, "to"):
                try:
                    cast(Any, model).to(device)
                except Exception:
                    pass

        self._loaded = True
        logger.info("Surya models loaded")

    def extract_text(
        self,
        image: np.ndarray,
        page: int = 1,
    ) -> List[OCRBlock]:
        self._ensure_loaded()

        try:
            from surya.ocr import run_ocr
        except Exception as exc:
            raise RuntimeError(
                "Could not import run_ocr from surya.ocr. "
                "Check your surya-ocr wrapper / version compatibility."
            ) from exc

        image_for_surya = self._resize_for_surya(image)
        pil_image = self._to_pil(image_for_surya)

        all_attempts: list[tuple[list[str], int]] = []
        best_blocks: List[OCRBlock] = []
        best_chars = 0

        for langs in _SURYA_LANG_CANDIDATES:
            try:
                predictions = run_ocr(
                    [pil_image],
                    [langs],
                    self._det_model,
                    self._det_processor,
                    self._rec_model,
                    self._rec_processor,
                )

                logger.info(
                    "Surya page=%d | langs=%s | predictions_type=%s | predictions_len=%s",
                    page,
                    langs,
                    type(predictions).__name__,
                    len(predictions) if predictions is not None else "None",
                )

                if not predictions:
                    all_attempts.append((langs, 0))
                    logger.info(
                        "Surya page=%d: langs=%s → empty predictions, trying next…",
                        page,
                        langs,
                    )
                    continue

                page_pred = predictions[0]
                self._debug_page_pred(page_pred, page, langs)

                blocks = self._convert_predictions(page_pred, page)
                all_attempts.append((langs, len(blocks)))

                if not blocks:
                    logger.info(
                        "Surya page=%d: langs=%s → 0 blocks, trying next…",
                        page,
                        langs,
                    )
                    continue

                char_count = sum(len((b.text or "").strip()) for b in blocks)
                logger.info(
                    "Surya page=%d: langs=%s → parsed %d OCR blocks | chars=%d",
                    page,
                    langs,
                    len(blocks),
                    char_count,
                )

                if char_count > best_chars:
                    best_blocks = blocks
                    best_chars = char_count

                # early stop – first language attempt is already good enough
                if len(blocks) >= 25 and char_count >= 1200:
                    return blocks

            except Exception as exc:
                logger.exception(
                    "Surya page=%d | langs=%s failed: %s",
                    page,
                    langs,
                    exc,
                )

        if best_blocks:
            return best_blocks

        logger.warning(
            "Surya page=%d: all language attempts returned 0 blocks. Attempts=%s",
            page,
            all_attempts,
        )
        return []

    def _debug_page_pred(self, page_pred: Any, page: int, langs: list[str]) -> None:
        try:
            logger.info(
                "Surya page=%d | langs=%s | page_pred_type=%s",
                page,
                langs,
                type(page_pred).__name__,
            )

            attrs = sorted(
                a for a in dir(page_pred)
                if not a.startswith("_")
            )
            logger.info(
                "Surya page=%d | langs=%s | page_pred_attrs=%s",
                page,
                langs,
                attrs,
            )

            if isinstance(page_pred, dict):
                logger.info(
                    "Surya dict keys: %s",
                    list(page_pred.keys()),
                )
                return

            candidate_fields = [
                "text_lines",
                "lines",
                "blocks",
                "regions",
                "predictions",
                "items",
            ]

            for field in candidate_fields:
                val = getattr(page_pred, field, None)
                if val is None:
                    continue

                try:
                    length = len(val)  # type: ignore[arg-type]
                except Exception:
                    length = "n/a"

                logger.info(
                    "Surya page=%d | langs=%s | field=%s | type=%s | len=%s",
                    page,
                    langs,
                    field,
                    type(val).__name__,
                    length,
                )

        except Exception as exc:
            logger.warning("Surya debug logging failed: %s", exc)

    def _convert_predictions(self, page_pred: Any, page: int) -> List[OCRBlock]:
        blocks: List[OCRBlock] = []

        if isinstance(page_pred, dict):
            text_lines = page_pred.get("text_lines") or []
            bboxes = page_pred.get("bboxes") or []
            polys = page_pred.get("polys") or []

            logger.info(
                "Surya page=%d | dict parse | text_lines=%d | bboxes=%d | polys=%d",
                page,
                len(text_lines),
                len(bboxes),
                len(polys),
            )

            for idx, text in enumerate(text_lines, start=1):
                text = (text or "").strip()
                if not text:
                    continue

                bbox_obj: Optional[BoundingBox] = None

                if idx - 1 < len(bboxes):
                    raw_bbox = bboxes[idx - 1]
                    try:
                        if raw_bbox is not None and len(raw_bbox) >= 4:
                            bbox_obj = BoundingBox(
                                x1=int(raw_bbox[0]),
                                y1=int(raw_bbox[1]),
                                x2=int(raw_bbox[2]),
                                y2=int(raw_bbox[3]),
                            )
                    except Exception:
                        bbox_obj = None

                if bbox_obj is None and idx - 1 < len(polys):
                    poly = polys[idx - 1]
                    try:
                        xs = [p[0] for p in poly]
                        ys = [p[1] for p in poly]
                        bbox_obj = BoundingBox(
                            x1=int(min(xs)),
                            y1=int(min(ys)),
                            x2=int(max(xs)),
                            y2=int(max(ys)),
                        )
                    except Exception:
                        bbox_obj = None

                blocks.append(
                    OCRBlock(
                        bounding_box=bbox_obj,
                        text=text,
                        confidence=0.85,
                        block_type="line",
                        engine="surya",
                        page=page,
                        reading_order=idx,
                    )
                )

            logger.info(
                "Surya page=%d | dict parse produced %d OCR blocks",
                page,
                len(blocks),
            )
            return blocks

        # fallback for object-style outputs
        raw_lines = self._extract_candidate_line_objects(page_pred)

        logger.info(
            "Surya page=%d | parsed candidate line objects = %d",
            page,
            len(raw_lines),
        )

        order = 1
        for line in raw_lines[:500]:
            text = self._extract_text(line)
            if not text:
                continue

            confidence = self._extract_confidence(line)
            bbox = self._extract_bbox(line)

            blocks.append(
                OCRBlock(
                    bounding_box=bbox,
                    text=text,
                    confidence=max(0.0, min(1.0, confidence)),
                    block_type="line",
                    engine="surya",
                    page=page,
                    reading_order=order,
                )
            )
            order += 1

        return blocks

    def _extract_candidate_line_objects(self, page_pred: Any) -> List[Any]:
        if isinstance(page_pred, dict):
            logger.info("Surya dict keys: %s", list(page_pred.keys()))

            for key in ["text_lines", "lines", "blocks", "regions", "items"]:
                val = page_pred.get(key)
                if isinstance(val, list):
                    logger.info("Using key '%s' with %d elements", key, len(val))
                    return val

            collected = []
            for k, v in page_pred.items():
                if isinstance(v, list):
                    logger.info("Collecting list from key '%s' (%d items)", k, len(v))
                    collected.extend(v)

            if collected:
                return collected

            return []

        direct_fields = ["text_lines", "lines"]
        for field in direct_fields:
            val = getattr(page_pred, field, None)
            if isinstance(val, Sequence) and not isinstance(val, (str, bytes)):
                return list(val)

        return []

    def _extract_text(self, obj: Any) -> str:
        for field in ("text", "label", "value", "content"):
            val = getattr(obj, field, None)
            if isinstance(val, str):
                val = val.strip()
                if val:
                    return val
        return ""

    def _extract_confidence(self, obj: Any) -> float:
        val = getattr(obj, "confidence", None)
        try:
            if val is not None:
                return float(val)
        except Exception:
            pass
        return 0.0

    def _extract_bbox(self, obj: Any) -> Optional[BoundingBox]:
        raw_bbox = getattr(obj, "bbox", None)
        if raw_bbox is not None:
            try:
                if len(raw_bbox) >= 4:
                    return BoundingBox(
                        x1=int(raw_bbox[0]),
                        y1=int(raw_bbox[1]),
                        x2=int(raw_bbox[2]),
                        y2=int(raw_bbox[3]),
                    )
            except Exception:
                pass

        polygon = getattr(obj, "polygon", None)
        if polygon:
            try:
                xs = [p[0] for p in polygon]
                ys = [p[1] for p in polygon]
                return BoundingBox(
                    x1=int(min(xs)),
                    y1=int(min(ys)),
                    x2=int(max(xs)),
                    y2=int(max(ys)),
                )
            except Exception:
                pass

        return None

    @staticmethod
    def _resize_for_surya(image: np.ndarray, max_long_side: int = 2600) -> np.ndarray:
        h, w = image.shape[:2]
        long_side = max(h, w)
        if long_side <= max_long_side:
            return image

        scale = max_long_side / long_side
        return cv2.resize(
            image,
            None,
            fx=scale,
            fy=scale,
            interpolation=cv2.INTER_CUBIC,
        )

    @staticmethod
    def _to_pil(image: np.ndarray):
        from PIL import Image

        if image.ndim == 2:
            return Image.fromarray(image, mode="L").convert("RGB")
        if image.shape[2] == 4:
            return Image.fromarray(image[:, :, :3][:, :, ::-1])
        return Image.fromarray(image[:, :, ::-1])