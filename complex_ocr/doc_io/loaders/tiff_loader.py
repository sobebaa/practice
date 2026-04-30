"""
doc_io/loaders/tiff_loader.py
================================
"""

from __future__ import annotations

from typing import List, cast

import cv2
import numpy as np
from PIL import Image, ImageOps


class TiffLoader:
    def load_all_frames(self, file_path: str) -> List[np.ndarray]:
        frames: List[np.ndarray] = []

        with Image.open(file_path) as pil_src:
            idx = 0
            while True:
                try:
                    pil_src.seek(idx)
                except EOFError:
                    break

                frame: Image.Image = pil_src.copy()
                frame = cast(Image.Image, ImageOps.exif_transpose(frame))

                if frame.mode in ("1", "L", "P", "I;16", "I"):
                    gray_img = cast(Image.Image, frame.convert("L"))
                    arr = np.array(gray_img)
                    frames.append(cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR))
                else:
                    rgb_img = cast(Image.Image, frame.convert("RGB"))
                    frames.append(np.array(rgb_img)[:, :, ::-1].copy())

                idx += 1

        return frames if frames else [self._load_single(file_path)]

    def is_multipage(self, file_path: str) -> bool:
        try:
            with Image.open(file_path) as pil:
                pil.seek(1)
                return True
        except EOFError:
            return False
        except Exception:
            return False

    @staticmethod
    def _load_single(file_path: str) -> np.ndarray:
        with Image.open(file_path) as opened:
            pil: Image.Image = opened.copy()

        pil = cast(Image.Image, ImageOps.exif_transpose(pil))

        if pil.mode in ("1", "L", "P", "I;16", "I"):
            gray_img = cast(Image.Image, pil.convert("L"))
            arr = np.array(gray_img)
            return cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)

        rgb_img = cast(Image.Image, pil.convert("RGB"))
        return np.array(rgb_img)[:, :, ::-1].copy()