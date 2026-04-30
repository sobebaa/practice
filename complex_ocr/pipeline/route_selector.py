"""
pipeline/route_selector.py
==========================
production route selector for tesseract-first OCR

routing policy:
- table pages -> table route
- ultra faint dense archival pages -> surya route
- low contrast pages -> weak_text route
- everything else -> normal_text route
"""

from __future__ import annotations

from dataclasses import dataclass

from config import OCRConfig
from pipeline.page_analyzer import PageAnalysis


@dataclass(slots=True)
class RouteDecision:
    route_name: str
    reason: str
    preferred_engine: str

class RouteSelector:
    def __init__(self, config: OCRConfig):
        self.config = config

    def decide(self, analysis: PageAnalysis) -> RouteDecision:
        enable_surya = bool(getattr(self.config, "enable_surya", True))
        surya_contrast_thr = float(getattr(self.config, "surya_contrast_threshold", 0.16))
        dense_text_thr = float(getattr(self.config, "dense_text_density_threshold", 0.09))

        if analysis.likely_table:
            return RouteDecision(
                route_name="table",
                reason="table_score_high",
                preferred_engine="tesseract",
            )

        if (
            enable_surya
            and analysis.effective_contrast <= surya_contrast_thr
            and analysis.likely_dense_text
            and analysis.text_density >= dense_text_thr
        ):
            return RouteDecision(
                route_name="surya",
                reason="dense_low_contrast_archival_page",
                preferred_engine="surya",
            )

        if analysis.is_ultra_faint:
            return RouteDecision(
                route_name="ultra_faint",
                reason="ultra_low_contrast",
                preferred_engine="surya" if enable_surya else "tesseract",
            )

        if analysis.is_low_contrast:
            return RouteDecision(
                route_name="weak_text",
                reason="low_contrast_text_page",
                preferred_engine="tesseract",
            )

        return RouteDecision(
            route_name="normal_text",
            reason="default_normal_route",
            preferred_engine="tesseract",
        )