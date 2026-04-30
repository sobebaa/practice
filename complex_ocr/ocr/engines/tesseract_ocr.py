"""
ocr/engines/tesseract_ocr.py
================================
Tesseract OCr
"""

from __future__ import annotations

from typing import List

import cv2
import numpy as np
import pytesseract

from config import OCRConfig
from domain.schemas import BoundingBox, OCRBlock


class TesseractOCREngine:
    def __init__(self, config: OCRConfig):
        self.config = config
        if config.tesseract_cmd:
            pytesseract.pytesseract.tesseract_cmd = config.tesseract_cmd

    def extract_lines(
        self,
        image: np.ndarray,
        page: int = 1,
        psm: int = 4,
    ) -> List[OCRBlock]:
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        data = pytesseract.image_to_data(
            rgb,
            lang=self.config.tesseract_lang,
            output_type=pytesseract.Output.DICT,
            config=f"--oem 3 --psm {psm}",
        )

        n = len(data["text"])
        blocks: List[OCRBlock] = []
        current_line_id = None
        words = []

        for i in range(n):
            text = (data["text"][i] or "").strip()
            try:
                conf = float(data["conf"][i]) / 100.0
            except Exception:
                conf = 0.0

            line_id = (
                data["page_num"][i],
                data["block_num"][i],
                data["par_num"][i],
                data["line_num"][i],
            )

            if current_line_id is None:
                current_line_id = line_id

            if line_id != current_line_id:
                block = self._build_line(words, page, psm)
                if block:
                    blocks.append(block)
                words = []
                current_line_id = line_id

            if text:
                x = int(data["left"][i])
                y = int(data["top"][i])
                w = int(data["width"][i])
                h = int(data["height"][i])
                words.append((text, conf, x, y, x + w, y + h))

        block = self._build_line(words, page, psm)
        if block:
            blocks.append(block)

        for idx, b in enumerate(blocks, start=1):
            b.reading_order = idx

        return blocks

    def extract_words(
        self,
        image: np.ndarray,
        page: int = 1,
        psm: int = 6,
        min_confidence: float = 0.0,
    ) -> List[OCRBlock]:
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        data = pytesseract.image_to_data(
            rgb,
            lang=self.config.tesseract_lang,
            output_type=pytesseract.Output.DICT,
            config=f"--oem 3 --psm {psm}",
        )

        n = len(data["text"])
        blocks: List[OCRBlock] = []
        order = 1

        for i in range(n):
            text = (data["text"][i] or "").strip()
            if not text:
                continue

            try:
                conf = float(data["conf"][i]) / 100.0
            except Exception:
                conf = 0.0

            if conf < min_confidence:
                continue

            x = int(data["left"][i])
            y = int(data["top"][i])
            w = int(data["width"][i])
            h = int(data["height"][i])

            if w <= 0 or h <= 0:
                continue

            blocks.append(
                OCRBlock(
                    bounding_box=BoundingBox(
                        x1=x,
                        y1=y,
                        x2=x + w,
                        y2=y + h,
                    ),
                    text=text,
                    confidence=max(0.0, min(1.0, conf)),
                    block_type="word",
                    engine=f"tesseract_words_psm_{psm}",
                    page=page,
                    reading_order=order,
                )
            )
            order += 1

        return blocks

    def extract_lines_line_level(
        self,
        image: np.ndarray,
        page: int = 1,
    ) -> List[OCRBlock]:
        regions = self._segment_text_lines(image)
        out: List[OCRBlock] = []

        for idx, (x1, y1, x2, y2) in enumerate(regions, start=1):
            crop = image[y1:y2, x1:x2]
            if crop is None or crop.size == 0:
                continue

            blocks = self.extract_lines(crop, page=page, psm=7)
            if not blocks:
                continue

            best = max(
                blocks,
                key=lambda b: len((b.text or "").strip()) * max(b.confidence, 0.01),
            )

            if best.bounding_box is not None:
                best.bounding_box.x1 += x1
                best.bounding_box.x2 += x1
                best.bounding_box.y1 += y1
                best.bounding_box.y2 += y1

            best.reading_order = idx
            best.engine = "tesseract_line_psm7"
            out.append(best)

        return out

    def text_stats(self, blocks: List[OCRBlock]) -> tuple[int, int]:
        line_count = len(blocks)
        char_count = sum(len((b.text or "").strip()) for b in blocks)
        return line_count, char_count

    @staticmethod
    def _build_line(words, page: int, psm: int):
        if not words:
            return None

        text = " ".join(w[0] for w in words).strip()
        if not text:
            return None

        conf = sum(w[1] for w in words) / len(words)
        x1 = min(w[2] for w in words)
        y1 = min(w[3] for w in words)
        x2 = max(w[4] for w in words)
        y2 = max(w[5] for w in words)

        return OCRBlock(
            bounding_box=BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2),
            text=text,
            confidence=conf,
            block_type="line",
            engine=f"tesseract_psm_{psm}",
            page=page,
            reading_order=0,
        )

    @staticmethod
    def _segment_text_lines(image: np.ndarray) -> list[tuple[int, int, int, int]]:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        bw = cv2.threshold(
            gray,
            0,
            255,
            cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU,
        )[1]

        h, w = bw.shape[:2]
        kernel = cv2.getStructuringElement(
            cv2.MORPH_RECT,
            (max(20, w // 40), 3),
        )
        merged = cv2.dilate(bw, kernel, iterations=1)

        contours, _ = cv2.findContours(
            merged,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )

        lines: list[tuple[int, int, int, int]] = []
        for cnt in contours:
            x, y, ww, hh = cv2.boundingRect(cnt)
            if ww < 80 or hh < 12:
                continue

            pad_x = 8
            pad_y = 4
            x1 = max(0, x - pad_x)
            y1 = max(0, y - pad_y)
            x2 = min(w, x + ww + pad_x)
            y2 = min(h, y + hh + pad_y)
            lines.append((x1, y1, x2, y2))

        lines.sort(key=lambda t: (t[1], t[0]))
        return lines