"""
ocr/merger.py
=============
OCR block deduplication and merging utilities
"""

from __future__ import annotations

import re
from typing import List, Optional

from domain.schemas import OCRBlock


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip()).lower()


def offset_blocks(blocks: List[OCRBlock], dx: int, dy: int) -> List[OCRBlock]:
    for block in blocks:
        bb = getattr(block, "bounding_box", None)
        if bb is None:
            continue

        try:
            bb.x1 += dx
            bb.x2 += dx
            bb.y1 += dy
            bb.y2 += dy
        except Exception:
            continue

    return blocks


def _x_center(block: OCRBlock) -> Optional[float]:
    bb = getattr(block, "bounding_box", None)
    if bb is None:
        return None
    x1 = getattr(bb, "x1", None)
    x2 = getattr(bb, "x2", None)
    if x1 is None or x2 is None:
        return None
    try:
        return (float(x1) + float(x2)) / 2.0
    except (TypeError, ValueError):
        return None


def _x_range(block: OCRBlock) -> Optional[tuple[float, float]]:
    bb = getattr(block, "bounding_box", None)
    if bb is None:
        return None
    x1 = getattr(bb, "x1", None)
    x2 = getattr(bb, "x2", None)
    if x1 is None or x2 is None:
        return None
    try:
        return float(x1), float(x2)
    except (TypeError, ValueError):
        return None


def _horizontal_overlap(
    block_a: OCRBlock,
    block_b: OCRBlock,
    proximity_ratio: float = 0.15,
) -> bool:
    ra = _x_range(block_a)
    rb = _x_range(block_b)

    if ra is None or rb is None:
        return False

    a1, a2 = ra
    b1, b2 = rb

    if a1 <= b2 and b1 <= a2:
        return True

    gap = max(0.0, b1 - a2) if b1 > a2 else max(0.0, a1 - b2)
    width_a = max(1.0, a2 - a1)
    width_b = max(1.0, b2 - b1)
    max_width = max(width_a, width_b)

    return gap < proximity_ratio * max_width


def _text_similarity(a: str, b: str) -> float:
    wa = set(_norm(a).split())
    wb = set(_norm(b).split())
    if not wa and not wb:
        return 1.0
    if not wa or not wb:
        return 0.0
    return len(wa & wb) / len(wa | wb)


def deduplicate_lines(
    blocks: List[OCRBlock],
    text_threshold: float = 0.82,
    proximity_ratio: float = 0.15,
) -> List[OCRBlock]:
    return blocks


def _spatial_key(block: OCRBlock) -> tuple:
    bb = getattr(block, "bounding_box", None)

    if bb is None:
        return (
            int(getattr(block, "page", 1) or 1),
            10**9,
            10**9,
            int(getattr(block, "reading_order", 0) or 0),
        )

    return (
        int(getattr(block, "page", 1) or 1),
        int(bb.y1 // 12) * 12,
        int(bb.x1),
        int(getattr(block, "reading_order", 0) or 0),
    )


def merge_page_blocks(
    blocks_list: List[List[OCRBlock]],
) -> List[OCRBlock]:
    merged: List[OCRBlock] = []
    for blocks in blocks_list:
        merged.extend(blocks)

    merged.sort(key=_spatial_key)

    for idx, block in enumerate(merged, start=1):
        block.reading_order = idx

    return merged