"""
postprocess/formatter.py
==============================

"""

from __future__ import annotations

from domain.schemas import OCRDocument


class OCRFormatter:
    @staticmethod
    def to_display_text(document: OCRDocument) -> str:
        def key(b):
            bb = b.bounding_box
            if bb is None:
                return (b.page, 10**9, 10**9, b.reading_order)
            return (b.page, bb.y1, bb.x1, b.reading_order)

        blocks = sorted(document.blocks, key=key)
        pages: dict[int, list[str]] = {}
        for block in blocks:
            if block.text.strip():
                pages.setdefault(block.page, []).append(block.text)

        parts: list[str] = []
        total_pages = len(sorted(pages))
        for i, page_num in enumerate(sorted(pages)):
            if document.page_count > 1:
                if i > 0:
                    parts.append(f"\n{'─' * 40}  стр. {page_num}  {'─' * 40}\n")
                else:
                    parts.append(f"── стр. {page_num} ──")
            # Paragraphs separated by blank line, not just newline
            parts.append("\n".join(pages[page_num]))

        return "\n".join(parts)

    @staticmethod
    def to_json(document: OCRDocument) -> str:
        return document.model_dump_json(indent=2, ensure_ascii=False)