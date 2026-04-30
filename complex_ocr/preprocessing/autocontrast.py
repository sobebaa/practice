"""
preprocessing/autocontrast.py
==============================
- PIL autocontrast
- mild denoise
- CLAHE
- PIL autocontrast
- mild denoise
- adaptive threshold
- soft background normalization
"""

from __future__ import annotations

import cv2
import numpy as np
from PIL import Image, ImageOps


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


def _to_pil_rgb(image: np.ndarray) -> Image.Image:
    if len(image.shape) == 2:
        rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    else:
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb)


def _to_gray(image: np.ndarray) -> np.ndarray:
    if len(image.shape) == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return image.copy()


def _to_bgr(gray: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def preprocess_autocontrast_clahe(image: np.ndarray) -> np.ndarray:
    image = _resize_to(image, 3200)

    pil = _to_pil_rgb(image)
    pil = ImageOps.autocontrast(pil, cutoff=1)

    rgb = np.array(pil)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    gray = cv2.fastNlMeansDenoising(gray, h=3)

    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    gray = clahe.apply(gray)

    return _to_bgr(gray)


def preprocess_autocontrast_thresh(image: np.ndarray) -> np.ndarray:
    image = _resize_to(image, 3400)

    pil = _to_pil_rgb(image)
    pil = ImageOps.autocontrast(pil, cutoff=1)

    rgb = np.array(pil)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    gray = cv2.fastNlMeansDenoising(gray, h=3)

    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    gray = clahe.apply(gray)

    binary = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        35,
        15,
    )

    return _to_bgr(binary)


def preprocess_autocontrast_bg_norm(image: np.ndarray) -> np.ndarray:
    image = _resize_to(image, 3400)

    pil = _to_pil_rgb(image)
    pil = ImageOps.autocontrast(pil, cutoff=1)

    rgb = np.array(pil)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    gray = cv2.fastNlMeansDenoising(gray, h=3)

    bg = cv2.GaussianBlur(gray, (71, 71), 0)
    norm = cv2.divide(
        gray.astype(np.float32),
        bg.astype(np.float32) + 1e-6,
    )
    norm = np.clip(norm * 205.0, 0, 255).astype(np.uint8)

    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
    norm = clahe.apply(norm)

    return _to_bgr(norm)