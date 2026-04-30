"""
segmentation/block_segmenter.py
===========================================

"""


from __future__ import annotations

from dataclasses import dataclass
from typing import List

import cv2
import numpy as np


@dataclass(slots=True)
class PageBlock:
    x1: int
    y1: int
    x2: int
    y2: int
    reading_order: int = 0


class BlockSegmenter:
    def __init__(self, min_block_area: int = 1200):
        self.min_block_area = min_block_area

    def segment(self, image: np.ndarray) -> List[PageBlock]:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        bw_otsu = cv2.threshold(
            gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
        )[1]

        bw_adapt = cv2.adaptiveThreshold(
            gray,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            31,
            12,
        )

        bw = cv2.bitwise_or(bw_otsu, bw_adapt)

        bw = cv2.medianBlur(bw, 3)

        h_img, w_img = gray.shape[:2]
        scale = max(h_img, w_img) / 3000.0

        kx = max(25, int(round(35 * scale)))
        ky = max(7, int(round(9 * scale)))
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kx, ky))

        merged = cv2.dilate(bw, kernel, iterations=1)

        contours, _ = cv2.findContours(
            merged,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE,
        )

        blocks: List[PageBlock] = []

        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            area = w * h

            if area < self.min_block_area:
                continue
            if w < 40 or h < 15:
                continue

            pad_x = max(8, int(w * 0.01))
            pad_y = max(6, int(h * 0.02))

            x1 = max(0, x - pad_x)
            y1 = max(0, y - pad_y)
            x2 = min(w_img, x + w + pad_x)
            y2 = min(h_img, y + h + pad_y)

            blocks.append(PageBlock(x1, y1, x2, y2))

        if not blocks:
            return [PageBlock(0, 0, w_img, h_img, 1)]

        blocks.sort(key=lambda b: (b.y1, b.x1))
        for idx, block in enumerate(blocks, start=1):
            block.reading_order = idx

        return blocks