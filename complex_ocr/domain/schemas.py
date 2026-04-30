"""
domain/schemas.py
================================
the basic data structure of the project: OCRBlock, OCRDocument, BoundingBox, etc
"""

from __future__ import annotations

from typing import List, Literal, Optional

from pydantic import BaseModel, Field


class BoundingBox(BaseModel):
    x1: int
    y1: int
    x2: int
    y2: int


class OCRBlock(BaseModel):
    bounding_box: Optional[BoundingBox] = None
    text: str
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    block_type: str = "text"
    engine: str = "unknown"
    page: int = 1
    reading_order: int = 0
    is_handwritten: bool = False
    preprocess_variant: Optional[str] = None


class OCRDocument(BaseModel):
    doc_id: Optional[str] = None
    title: Optional[str] = None
    source_url: Optional[str] = None
    source_path: str
    source_type: Literal["pdf", "tiff", "image", "text"]
    processing_mode: Literal["direct_text", "printed_ocr", "handwritten_ocr", "mixed_ocr"]
    blocks: List[OCRBlock]
    page_count: int = 1
    rescue_used: bool = False