"""
doc_io/loaders/image_loader.py
================================
"""

from __future__ import annotations

import cv2
import numpy as np
from PIL import Image, ImageOps


class ImageLoader:

    def load(self, file_path: str) -> np.ndarray:
        with Image.open(file_path) as opened:
            pil = opened.copy()

        pil = ImageOps.exif_transpose(pil)

        if pil is None:
            raise ValueError("Failed to load image")

        if pil.mode in ("1", "L", "P", "I;16", "I"):
            gray_img = pil.convert("L")
            arr = np.array(gray_img)
            return cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)

        rgb_img = pil.convert("RGB")
        return np.array(rgb_img)[:, :, ::-1].copy()