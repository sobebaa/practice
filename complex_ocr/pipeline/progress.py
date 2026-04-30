"""
pipeline/progress.py
====================
lightweight progress events for OCR pipeline
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional
import logging

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class OCRProgressEvent:
    stage: str
    file_path: str = ""
    page: int = 0
    page_count: int = 0
    route: str = ""
    engine: str = ""
    message: str = ""
    percent: float = 0.0


ProgressCallback = Callable[[OCRProgressEvent], None]


def emit_progress(
    callback: Optional[ProgressCallback],
    **kwargs,
) -> None:
    if callback is None:
        return
    try:
        callback(OCRProgressEvent(**kwargs))
    except Exception as exc:
        logger.debug("Progress callback failed: %s", exc)


class TerminalProgressPrinter:
    def __call__(self, event: OCRProgressEvent) -> None:
        parts = [f"stage={event.stage}"]

        if event.file_path:
            parts.append(f"file={event.file_path}")

        if event.page_count > 0:
            parts.append(f"page={event.page}/{event.page_count}")
        elif event.page > 0:
            parts.append(f"page={event.page}")

        if event.route:
            parts.append(f"route={event.route}")

        if event.engine:
            parts.append(f"engine={event.engine}")

        if event.percent > 0:
            parts.append(f"progress={event.percent:.1f}%")

        if event.message:
            parts.append(f"msg={event.message}")

        logger.info("PROGRESS | %s", " | ".join(parts))