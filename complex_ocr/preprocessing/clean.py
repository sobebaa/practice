"""
preprocessing/clean.py
==============================

"""

from __future__ import annotations

import cv2
import numpy as np
from skimage.filters import threshold_niblack, threshold_sauvola


def _resize_to(image: np.ndarray, target_long_side: int) -> np.ndarray:
    if image is None or image.size == 0:
        return image

    h, w = image.shape[:2]
    long_side = max(h, w)
    if long_side >= target_long_side:
        return image

    scale = target_long_side / long_side
    return cv2.resize(
        image,
        None,
        fx=scale,
        fy=scale,
        interpolation=cv2.INTER_CUBIC,
    )


def _to_gray(image: np.ndarray) -> np.ndarray:
    if len(image.shape) == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return image.copy()


def _to_bgr(gray: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def preprocess_clean(image: np.ndarray) -> np.ndarray:

    image = _resize_to(image, 2600)
    gray = _to_gray(image)
    gray = cv2.fastNlMeansDenoising(gray, h=2)

    clahe = cv2.createCLAHE(clipLimit=1.2, tileGridSize=(8, 8))
    gray = clahe.apply(gray)

    return _to_bgr(gray)


def preprocess_scan(image: np.ndarray) -> np.ndarray:
    image = _resize_to(image, 2800)
    gray = _to_gray(image)
    gray = cv2.fastNlMeansDenoising(gray, h=3)

    clahe = cv2.createCLAHE(clipLimit=1.6, tileGridSize=(8, 8))
    gray = clahe.apply(gray)

    return _to_bgr(gray)


def preprocess_tif_soft(image: np.ndarray) -> np.ndarray:
    image = _resize_to(image, 3000)
    gray = _to_gray(image)
    gray = cv2.fastNlMeansDenoising(gray, h=2)

    clahe = cv2.createCLAHE(clipLimit=1.4, tileGridSize=(8, 8))
    gray = clahe.apply(gray)

    return _to_bgr(gray)


def preprocess_tif_sauvola(image: np.ndarray) -> np.ndarray:
    image = _resize_to(image, 3200)
    gray = _to_gray(image)
    gray = cv2.fastNlMeansDenoising(gray, h=3)

    thresh = threshold_sauvola(gray, window_size=31, k=0.18)
    binary = (gray > thresh).astype(np.uint8) * 255

    return _to_bgr(binary)