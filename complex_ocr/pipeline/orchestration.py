"""
pipeline/orchestration.py
========================
factory for creating the adaptive OCR pipeline and attaching metadata
"""

from __future__ import annotations

import hashlib
from pathlib import Path

from config import OCRConfig
from domain.schemas import OCRDocument
from pipeline.adaptive_document_pipeline import AdaptiveDocumentPipeline


from typing import Optional
from pipeline.progress import ProgressCallback


def make_pipeline(
    cfg: OCRConfig,
    progress_callback: Optional[ProgressCallback] = None,
):
    return AdaptiveDocumentPipeline(
        cfg,
        progress_callback=progress_callback,
    )


def attach_metadata(doc: OCRDocument, fp: Path, root: Path | None = None) -> OCRDocument:
    resolved = fp.resolve()
    doc.source_path = str(resolved)
    doc.doc_id = doc.doc_id or hashlib.md5(str(resolved).encode()).hexdigest()

    if root:
        try:
            doc.title = doc.title or str(resolved.relative_to(root.resolve()))
        except ValueError:
            doc.title = doc.title or resolved.name
    else:
        doc.title = doc.title or resolved.name

    try:
        doc.source_url = doc.source_url or resolved.as_uri()
    except Exception:
        pass

    return doc