"""
preprocessing/deskew.py
==============================

"""

from __future__ import annotations

import cv2
import numpy as np


class PageDeskewer:
    def __init__(
        self,
        min_angle: float = 0.8,
        max_angle: float = 7.0,
        enabled: bool = True,
    ):
        self.min_angle = min_angle
        self.max_angle = max_angle
        self.enabled = enabled

    def deskew(self, image: np.ndarray) -> np.ndarray:
        if not self.enabled or image is None or image.size == 0:
            return image

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        bw = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]

        coords = np.column_stack(np.where(bw > 0))
        if len(coords) < 100:
            return image

        angle = cv2.minAreaRect(coords)[-1]
        if angle < -45:
            angle = 90 + angle

        if abs(angle) < self.min_angle or abs(angle) > self.max_angle:
            return image

        h, w = image.shape[:2]
        center = (w // 2, h // 2)
        matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
        return cv2.warpAffine(
            image, matrix, (w, h),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REPLICATE,
        )
