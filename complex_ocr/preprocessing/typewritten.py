"""
preprocessing/typewritten.py
==============================
Typewriter-oriented preprocessing variants

Variants:
- ultrasoft: very gentle background normalization, minimal denoise
- soft: background normalization + mild CLAHE
- stroke: blackhat-based stroke emphasis
"""

from __future__ import annotations

import cv2
import numpy as np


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


def _divide_bg(gray: np.ndarray, blur_ksize: int = 61) -> np.ndarray:
    bg = cv2.GaussianBlur(gray, (blur_ksize, blur_ksize), 0)
    norm = cv2.divide(
        gray.astype(np.float32),
        bg.astype(np.float32) + 1e-6,
    )
    return np.clip(norm * 205.0, 0, 255).astype(np.uint8)


def preprocess_typewritten_ultrasoft(image: np.ndarray) -> np.ndarray:
    image = _resize_to(image, 3000)
    gray = _to_gray(image)

    gray = cv2.fastNlMeansDenoising(gray, h=1)
    norm = _divide_bg(gray, blur_ksize=71)

    return _to_bgr(norm)


def preprocess_typewritten_soft(image: np.ndarray) -> np.ndarray:
    image = _resize_to(image, 3200)
    gray = _to_gray(image)

    gray = cv2.fastNlMeansDenoising(gray, h=2)
    norm = _divide_bg(gray, blur_ksize=61)

    clahe = cv2.createCLAHE(clipLimit=1.4, tileGridSize=(8, 8))
    norm = clahe.apply(norm)

    return _to_bgr(norm)


def preprocess_typewritten_stroke(image: np.ndarray) -> np.ndarray:
    image = _resize_to(image, 3300)
    gray = _to_gray(image)

    gray = cv2.fastNlMeansDenoising(gray, h=2)
    norm = _divide_bg(gray, blur_ksize=61)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
    blackhat = cv2.morphologyEx(norm, cv2.MORPH_BLACKHAT, kernel)
    blackhat = cv2.normalize(
        blackhat,
        np.zeros_like(blackhat),
        0,
        255,
        cv2.NORM_MINMAX,
    )

    clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8))
    enhanced = clahe.apply(blackhat)

    return _to_bgr(enhanced)