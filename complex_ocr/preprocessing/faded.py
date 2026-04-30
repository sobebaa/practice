"""
preprocessing/faded.py
==============================

"""

from __future__ import annotations

import cv2
import numpy as np
from skimage.filters import threshold_sauvola


def _resize_to(image: np.ndarray, target_long_side: int) -> np.ndarray:
    if image is None or image.size == 0:
        return image
    h, w = image.shape[:2]
    long_side = max(h, w)
    if long_side >= target_long_side:
        return image
    scale = target_long_side / long_side
    return cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)


def _to_gray(image: np.ndarray) -> np.ndarray:
    if len(image.shape) == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return image.copy()


def _divide_bg(gray: np.ndarray, blur_ksize: int = 81) -> np.ndarray:
    # background field estimation by heavy Gaussian blur + pixel division. removes uneven illumination/yellowed paper tone.
    
    bg = cv2.GaussianBlur(gray, (blur_ksize, blur_ksize), 0)
    norm = cv2.divide(
        gray.astype(np.float32),
        bg.astype(np.float32) + 1e-6,
    )
    return np.clip(norm * 210.0, 0, 255).astype(np.uint8)


def _apply_clahe(gray: np.ndarray, clip: float, tile: int) -> np.ndarray:
    clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=(tile, tile))
    return clahe.apply(gray)


def _apply_gamma(gray: np.ndarray, gamma: float) -> np.ndarray:
    lut = np.array(
        [int(255 * ((i / 255.0) ** gamma)) for i in range(256)],
        dtype=np.uint8,
    )
    return cv2.LUT(gray, lut)


def _denoise(gray: np.ndarray, h: int = 5) -> np.ndarray:
    return cv2.fastNlMeansDenoising(
        gray, h=h, templateWindowSize=7, searchWindowSize=21
    )


def _to_bgr(gray: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def preprocess_faded(image: np.ndarray) -> np.ndarray:
    image = _resize_to(image, 3600)
    gray = _to_gray(image)
    norm = _divide_bg(gray, blur_ksize=81)
    enhanced = _apply_clahe(norm, clip=4.0, tile=8)
    enhanced = _apply_gamma(enhanced, gamma=0.55)
    enhanced = _denoise(enhanced, h=5)
    return _to_bgr(enhanced)


def preprocess_faded_sauvola(image: np.ndarray) -> np.ndarray:
    image = _resize_to(image, 3600)
    gray = _to_gray(image)
    norm = _divide_bg(gray, blur_ksize=81)
    enhanced = _apply_clahe(norm, clip=3.5, tile=8)
    enhanced = _denoise(enhanced, h=4)
    thresh = threshold_sauvola(enhanced, window_size=51, k=0.28)
    binary = (enhanced > thresh).astype(np.uint8) * 255
    return _to_bgr(binary)


def preprocess_faded_morph(image: np.ndarray) -> np.ndarray:
    image = _resize_to(image, 3400)
    gray = _to_gray(image)
    norm = _divide_bg(gray, blur_ksize=71)
    enhanced = _apply_clahe(norm, clip=3.0, tile=8)
    enhanced = _denoise(enhanced, h=5)

    binary = cv2.adaptiveThreshold(
        enhanced,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        blockSize=31,
        C=8,
    )
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=1)
    binary = cv2.bitwise_not(binary)
    return _to_bgr(binary)


def preprocess_faded_multiscale(image: np.ndarray) -> np.ndarray:
    image = _resize_to(image, 3600)
    gray = _to_gray(image)
    norm = _divide_bg(gray, blur_ksize=91)
    norm = _denoise(norm, h=3)

    coarse = _apply_clahe(norm, clip=3.0, tile=16)
    fine = _apply_clahe(norm, clip=5.0, tile=4)

    fused = cv2.addWeighted(coarse, 0.55, fine, 0.45, 0)
    fused = _apply_gamma(fused, gamma=0.60)
    fused = _denoise(fused, h=4)
    return _to_bgr(fused)


def preprocess_faded_blackhat(image: np.ndarray) -> np.ndarray:
    image = _resize_to(image, 3600)
    gray = _to_gray(image)
    norm = _divide_bg(gray, blur_ksize=81)

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
    blackhat = cv2.morphologyEx(norm, cv2.MORPH_BLACKHAT, kernel)

    enhanced = cv2.normalize(
        blackhat,
        np.zeros_like(blackhat),
        0,
        255,
        cv2.NORM_MINMAX,
    )
    enhanced = _apply_clahe(enhanced, clip=3.0, tile=8)
    enhanced = _denoise(enhanced, h=4)

    return _to_bgr(enhanced)


def faded_variants(image: np.ndarray) -> dict[str, np.ndarray]:
    return {
        "faded":            preprocess_faded(image),
        "faded_sauvola":    preprocess_faded_sauvola(image),
        "faded_morph":      preprocess_faded_morph(image),
        "faded_multiscale": preprocess_faded_multiscale(image),
        "faded_blackhat":   preprocess_faded_blackhat(image),
    }