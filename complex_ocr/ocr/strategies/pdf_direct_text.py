"""
ocr/strategies/pdf_direct_text.py
==============================
direct text extraction for PDFs with embedded text. no OCR, no preprocessing
"""

from __future__ import annotations

from typing import List

from domain.schemas import OCRBlock


class PDFDirectTextStrategy:
    def extract_blocks(self, pages_text: List[str]) -> List[OCRBlock]:
        blocks: List[OCRBlock] = []
        order = 1

        for page_num, page_text in enumerate(pages_text, start=1):
            paragraphs = [p.strip() for p in page_text.split("\n") if p.strip()]
            for para in paragraphs:
                blocks.append(
                    OCRBlock(
                        text=para,
                        confidence=1.0,
                        block_type="paragraph",
                        engine="pdf_text_extractor",
                        page=page_num,
                        reading_order=order,
                    )
                )
                order += 1

        return blocks