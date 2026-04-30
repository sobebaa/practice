"""
postprocess/text_cleaner.py
============================
Post-processing stage that runs after OCR and before the formatter
"""

from __future__ import annotations

import re
from typing import List, Optional

from domain.schemas import BoundingBox, OCRBlock


# Internal helpers
def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())


def _word_set(text: str) -> set[str]:
    return set(re.findall(r"\w+", _norm(text)))


def _jaccard(a: str, b: str) -> float:
    wa, wb = _word_set(a), _word_set(b)
    if not wa and not wb:
        return 1.0
    if not wa or not wb:
        return 0.0
    return len(wa & wb) / len(wa | wb)


def _bbox(block: OCRBlock) -> Optional[BoundingBox]:
    return getattr(block, "bounding_box", None)


def _x_center(block: OCRBlock) -> Optional[float]:
    bb = _bbox(block)
    if bb is None:
        return None
    try:
        return (float(bb.x1) + float(bb.x2)) / 2.0
    except (TypeError, ValueError):
        return None


def _y_top(block: OCRBlock) -> float:
    bb = _bbox(block)
    if bb is None:
        return 0.0
    try:
        return float(bb.y1)
    except (TypeError, ValueError):
        return 0.0


def _y_bottom(block: OCRBlock) -> float:
    bb = _bbox(block)
    if bb is None:
        return 0.0
    try:
        return float(bb.y2)
    except (TypeError, ValueError):
        return 0.0


def _avg_confidence(blocks: List[OCRBlock]) -> float:
    if not blocks:
        return 0.0
    return sum(float(getattr(b, "confidence", 0.5) or 0.5) for b in blocks) / len(blocks)


def _column_text(blocks: List[OCRBlock]) -> str:
    return " ".join(_norm(b.text or "") for b in blocks if (b.text or "").strip())


def _ends_with_sentence_break(text: str) -> bool:
    stripped = text.rstrip()
    return bool(stripped) and stripped[-1] in ".!?…"


def _starts_with_capital(text: str) -> bool:
    stripped = text.lstrip()
    return bool(stripped) and stripped[0].isupper()

def _clean_ocr_text(text: str) -> str:
    text = re.sub(r"\s+", " ", text or "").strip()

    # склейка слов, которые OCR разорвал внутри одного слова
    text = re.sub(
        r"([А-Яа-яӘәҒғҚқҢңӨөҰұҮүҺһІі])\s+([а-яәғқңөұүһі]{1,4})(?=\s|$)",
        r"\1\2",
        text,
    )

    # убрать пробел перед знаками
    text = re.sub(r"\s+([,.;:!?])", r"\1", text)

    return text


# Block-level deduplication (same page, near-identical text)

def deduplicate_blocks(
    blocks: List[OCRBlock],
    similarity_threshold: float = 0.82,
) -> List[OCRBlock]:
    kept: List[OCRBlock] = []
    removed: set[int] = set()

    for i, bi in enumerate(blocks):
        if i in removed:
            continue
        ti = _norm(bi.text or "")
        if not ti:
            kept.append(bi)
            continue

        for j in range(i + 1, len(blocks)):
            if j in removed:
                continue
            bj = blocks[j]
            if getattr(bi, "page", 1) != getattr(bj, "page", 1):
                continue
            tj = _norm(bj.text or "")
            if not tj:
                continue
            if abs(len(ti) - len(tj)) > max(len(ti), len(tj)) * 0.5:
                continue
            if _jaccard(ti, tj) >= similarity_threshold:
                removed.add(j)

        kept.append(bi)

    return kept


# Column detection and handling

def _detect_gutter(
    centers: List[float],
    page_x1: float,
    page_x2: float,
    column_gap_ratio: float = 0.10,
) -> Optional[float]:
    page_w = max(page_x2 - page_x1, 1.0)
    mid_lo = page_x1 + page_w * 0.28
    mid_hi = page_x1 + page_w * 0.72

    mid_centers = [c for c in centers if mid_lo <= c <= mid_hi]
    if not mid_centers:
        return None

    n_bins = 24
    bin_width = (mid_hi - mid_lo) / n_bins
    bins = [0] * n_bins
    for c in mid_centers:
        idx = min(n_bins - 1, int((c - mid_lo) / bin_width))
        bins[idx] += 1

    min_count = min(bins)
    gutter_bin = bins.index(min_count)
    gutter_density = min_count / max(len(mid_centers), 1)

    if gutter_density > column_gap_ratio:
        return None

    return mid_lo + (gutter_bin + 0.5) * bin_width


def fix_column_reading_order(
    blocks: List[OCRBlock],
    column_gap_ratio: float = 0.10,
    duplicate_col_threshold: float = 0.55,
) -> List[OCRBlock]:
    if not blocks:
        return blocks

    pages: dict[int, List[OCRBlock]] = {}
    for b in blocks:
        pg = getattr(b, "page", 1) or 1
        pages.setdefault(pg, []).append(b)

    result: List[OCRBlock] = []

    for page_num in sorted(pages):
        page_blocks = pages[page_num]

        centers: List[float] = []
        x1_vals: List[float] = []
        x2_vals: List[float] = []
        for b in page_blocks:
            xc = _x_center(b)
            bb = _bbox(b)
            if xc is not None:
                centers.append(xc)
            if bb is not None:
                try:
                    x1_vals.append(float(bb.x1))
                    x2_vals.append(float(bb.x2))
                except (TypeError, ValueError):
                    pass

        if len(centers) < 6 or not x1_vals or not x2_vals:
            result.extend(sorted(page_blocks, key=lambda b: (
                getattr(b, "reading_order", 0), _y_top(b)
            )))
            continue

        page_x1 = min(x1_vals)
        page_x2 = max(x2_vals)

        gutter_x = _detect_gutter(centers, page_x1, page_x2, column_gap_ratio)

        if gutter_x is None:
            result.extend(sorted(page_blocks, key=lambda b: (
                getattr(b, "reading_order", 0), _y_top(b)
            )))
            continue

        left_col  = [b for b in page_blocks if (_x_center(b) or 0.0) <  gutter_x]
        right_col = [b for b in page_blocks if (_x_center(b) or 0.0) >= gutter_x]
        no_bbox   = [b for b in page_blocks if _x_center(b) is None]

        left_col  = sorted(left_col,  key=_y_top)
        right_col = sorted(right_col, key=_y_top)

        left_text  = _column_text(left_col)
        right_text = _column_text(right_col)
        col_similarity = _jaccard(left_text, right_text) if left_text and right_text else 0.0

        if col_similarity >= duplicate_col_threshold:
            left_conf   = _avg_confidence(left_col)
            right_conf  = _avg_confidence(right_col)
            left_chars  = sum(len((b.text or "").strip()) for b in left_col)
            right_chars = sum(len((b.text or "").strip()) for b in right_col)

            total_chars = max(left_chars + right_chars, 1)
            left_score  = 0.6 * left_conf  + 0.4 * (left_chars  / total_chars)
            right_score = 0.6 * right_conf + 0.4 * (right_chars / total_chars)

            best_col = left_col if left_score >= right_score else right_col

            for order, b in enumerate(best_col + no_bbox, start=1):
                b.reading_order = order

            result.extend(best_col + no_bbox)

        else:
            ordered = left_col + no_bbox + right_col
            for order, b in enumerate(ordered, start=1):
                b.reading_order = order
            result.extend(ordered)

    return result


# Paragraph reconstruction

def join_lines_into_paragraphs(
    blocks: List[OCRBlock],
    max_line_gap_ratio: float = 1.2,
    min_line_height: int = 8,
) -> List[OCRBlock]:
    if not blocks:
        return blocks

    pages: dict[int, List[OCRBlock]] = {}
    for b in blocks:
        pg = getattr(b, "page", 1) or 1
        pages.setdefault(pg, []).append(b)

    result: List[OCRBlock] = []

    for page_num in sorted(pages):
        page_blocks = sorted(pages[page_num], key=lambda b: (
            getattr(b, "reading_order", 0),
            _y_top(b),
        ))

        heights = []
        for b in page_blocks:
            bb = _bbox(b)
            if bb is not None:
                try:
                    h = float(bb.y2) - float(bb.y1)
                    if h >= min_line_height:
                        heights.append(h)
                except (TypeError, ValueError):
                    pass
        typical_height = sorted(heights)[len(heights) // 2] if heights else 30.0
        break_gap = typical_height * max_line_gap_ratio

        x_centers: list[float] = []

        for b in page_blocks:
            xc = _x_center(b)
            if xc is not None:
                x_centers.append(xc)

        page_span = (max(x_centers) - min(x_centers)) if len(x_centers) >= 2 else 0.0
        x_jump_threshold = page_span * 0.35

        para_lines: List[OCRBlock] = []
        last_y2: Optional[float] = None
        last_xc: Optional[float] = None

        def _flush(lines: List[OCRBlock]) -> Optional[OCRBlock]:
            if not lines:
                return None

            parts = []
            for b in lines:
                t = (b.text or "").strip()
                if not t:
                    continue
                if t.endswith("-") and len(t) > 2 and t[-2].isalpha():
                    t = t[:-1]
                parts.append(t)

            text = " ".join(parts).strip()
            text = _clean_ocr_text(text)

            if not text:
                return None

            first  = lines[0]
            bb_list: list[BoundingBox] = []

            for b in lines:
                bb = _bbox(b)
                if bb is not None:
                    bb_list.append(bb)

            merged_bb: Optional[BoundingBox] = None

            if bb_list:
                merged_bb = BoundingBox(
                    x1=min(bb.x1 for bb in bb_list),
                    y1=min(bb.y1 for bb in bb_list),
                    x2=max(bb.x2 for bb in bb_list),
                    y2=max(bb.y2 for bb in bb_list),
                )
            return OCRBlock(
                text=text,
                confidence=round(_avg_confidence(lines), 4),
                page=getattr(first, "page", page_num),
                reading_order=getattr(first, "reading_order", 0),
                block_type="paragraph",
                engine=getattr(first, "engine", ""),
                bounding_box=merged_bb,
                is_handwritten=getattr(first, "is_handwritten", False),
            )

        for block in page_blocks:
            text = (block.text or "").strip()
            if not text:
                continue

            bb = _bbox(block)
            y1_cur: Optional[float] = None
            y2_cur: Optional[float] = None
            xc_cur = _x_center(block)
            if bb is not None:
                try:
                    y1_cur = float(bb.y1)
                    y2_cur = float(bb.y2)
                except (TypeError, ValueError):
                    pass

            if not para_lines:
                para_lines.append(block)
                last_y2 = y2_cur
                last_xc = xc_cur
                continue

            gap: Optional[float] = None
            if last_y2 is not None and y1_cur is not None:
                gap = y1_cur - last_y2

            x_jumped = (
                x_jump_threshold > 0
                and last_xc is not None
                and xc_cur is not None
                and abs(xc_cur - last_xc) > x_jump_threshold
            )

            new_para = False
            is_article_start = bool(re.match(r"^(Статья|СТАТЬЯ)\s+\d+", text))
            is_short_heading = len(text) <= 80 and not text.endswith((".", ",", ";"))

            if is_article_start or is_short_heading:
                new_para = True
            if x_jumped:
                new_para = True
            elif gap is not None:
                if gap > break_gap:
                    new_para = True
                elif gap > typical_height * 0.8:
                    prev_text = (para_lines[-1].text or "").strip()
                    if _ends_with_sentence_break(prev_text) and _starts_with_capital(text):
                        new_para = True

            if new_para:
                flushed = _flush(para_lines)
                if flushed:
                    result.append(flushed)
                para_lines = [block]
            else:
                para_lines.append(block)

            last_y2 = y2_cur if y2_cur is not None else last_y2
            last_xc = xc_cur if xc_cur is not None else last_xc

        flushed = _flush(para_lines)
        if flushed:
            result.append(flushed)

    return result


# Facade

class TextCleaner:
    def __init__(
        self,
        dedup_threshold: float = 0.82,
        join_paragraphs: bool = False,
        fix_columns: bool = False,
        max_line_gap_ratio: float = 1.8,
        column_gap_ratio: float = 0.10,
        duplicate_col_threshold: float = 0.55,
    ):
        self.dedup_threshold = dedup_threshold
        self.join_paragraphs = join_paragraphs
        self.fix_columns = fix_columns
        self.max_line_gap_ratio = max_line_gap_ratio
        self.column_gap_ratio = column_gap_ratio
        self.duplicate_col_threshold = duplicate_col_threshold

    def clean(self, blocks: List[OCRBlock]) -> List[OCRBlock]:
        if not blocks:
            return blocks

        blocks = deduplicate_blocks(blocks, self.dedup_threshold)
        blocks = sort_blocks_by_position(blocks)

        if self.fix_columns:
            blocks = fix_column_reading_order(
                blocks,
                column_gap_ratio=self.column_gap_ratio,
                duplicate_col_threshold=self.duplicate_col_threshold,
            )

        if self.join_paragraphs:
            blocks = join_lines_into_paragraphs(
                blocks,
                max_line_gap_ratio=self.max_line_gap_ratio,
            )

        return blocks
    
def sort_blocks_by_position(blocks: List[OCRBlock]) -> List[OCRBlock]:
    sorted_blocks = sorted(
        blocks,
        key=lambda b: (
            getattr(b, "page", 1),
            _y_top(b),
            _x_center(b) or 0,
            getattr(b, "reading_order", 0),
        ),
    )

    for idx, block in enumerate(sorted_blocks, start=1):
        block.reading_order = idx

    return sorted_blocks