"""
pipeline/adaptive_document_pipeline.py
=====================================
main adaptive OCR pipeline with OCR-free page analysis

- PageAnalyzer + RouteSelector for OCR-free routing
- Tesseract is the main engine for normal/weak/table routes
- Surya is used for hard and medium-hard pages when warranted
- direct PDF text is preferred when available
- progress callback is supported for terminal/UI progress reporting
"""

from __future__ import annotations

import logging
from typing import List, Literal, Optional

import numpy as np

from classification.quality_estimator import TextQualityEvaluator
from config import OCRConfig
from doc_io.extractors.pdf_extractor import PDFExtractor
from doc_io.file_router import FileRouter
from doc_io.loaders.image_loader import ImageLoader
from doc_io.loaders.tiff_loader import TiffLoader
from domain.schemas import OCRBlock, OCRDocument
from ocr.engines.surya_ocr import SuryaOCREngine
from ocr.engines.tesseract_ocr import TesseractOCREngine
from ocr.merger import merge_page_blocks
from ocr.strategies.pdf_direct_text import PDFDirectTextStrategy
from pipeline.page_analyzer import PageAnalyzer, PageAnalysis
from pipeline.progress import ProgressCallback, emit_progress
from pipeline.route_selector import RouteSelector
from pipeline.routes.normal_text_pipeline import NormalTextPipeline
from pipeline.routes.table_pipeline import TablePipeline
from pipeline.routes.ultra_faint_pipeline import UltraFaintPipeline
from pipeline.routes.weak_text_pipeline import WeakTextPipeline
from postprocess.text_cleaner import TextCleaner

logger = logging.getLogger(__name__)


class AdaptiveDocumentPipeline:
    def __init__(
        self,
        config: OCRConfig,
        progress_callback: Optional[ProgressCallback] = None,
    ):
        self.config = config
        self.progress_callback = progress_callback

        self.file_router = FileRouter()
        self.pdf_extractor = PDFExtractor(config)
        self.tiff_loader = TiffLoader()
        self.img_loader = ImageLoader()
        self.pdf_direct = PDFDirectTextStrategy()

        self.tesseract = (
            TesseractOCREngine(config)
            if getattr(config, "enable_tesseract_ocr", True)
            else None
        )

        self.surya = (
            SuryaOCREngine(config)
            if getattr(config, "enable_surya_ocr", False)
            else None
        )

        self.corrector = None
        if getattr(config, "enable_postcorrect", False):
            from postprocess.correction.generic_normalizer import GenericOCRNormalizer
            self.corrector = GenericOCRNormalizer(config)

        self.analyzer = PageAnalyzer(config)
        self.route_selector = RouteSelector(config)
        self.quality = TextQualityEvaluator()

        self.normal_text_pipeline = NormalTextPipeline(
            config=config,
            tesseract=self.tesseract,
            corrector=self.corrector,
        )
        self.weak_text_pipeline = WeakTextPipeline(
            config=config,
            tesseract=self.tesseract,
            corrector=self.corrector,
        )
        self.table_pipeline = TablePipeline(
            config=config,
            tesseract=self.tesseract,
            corrector=self.corrector,
        )
        self.ultra_faint_pipeline = UltraFaintPipeline(
            config=config,
            tesseract=self.tesseract,
            surya=self.surya,
            corrector=self.corrector,
        )

        self._text_cleaner = TextCleaner(
            dedup_threshold=0.92,
            join_paragraphs=False,
            fix_columns=False,
        )

    def _emit_progress(
        self,
        stage: str,
        file_path: str = "",
        page: int = 0,
        page_count: int = 0,
        route: str = "",
        engine: str = "",
        message: str = "",
        percent: float = 0.0,
    ) -> None:
        emit_progress(
            self.progress_callback,
            stage=stage,
            file_path=file_path,
            page=page,
            page_count=page_count,
            route=route,
            engine=engine,
            message=message,
            percent=percent,
        )

    def run(self, file_path: str) -> OCRDocument:
        source_type = self.file_router.detect_type(file_path)
        self._emit_progress(
            stage="document_start",
            file_path=file_path,
            message=f"Start processing {file_path}",
        )

        if source_type == "text":
            return self._process_text(file_path)
        if source_type == "pdf":
            return self._process_pdf(file_path)
        if source_type == "tiff":
            return self._process_tiff(file_path)
        if source_type == "image":
            return self._process_image(file_path)

        raise ValueError(f"Unsupported source type: {source_type!r}")

    def _process_text(self, file_path: str) -> OCRDocument:
        with open(file_path, encoding="utf-8", errors="replace") as f:
            lines = [line.strip() for line in f if line.strip()]

        blocks = [
            OCRBlock(
                text=t,
                confidence=1.0,
                block_type="line",
                engine="text_reader",
                page=1,
                reading_order=i,
            )
            for i, t in enumerate(lines, start=1)
        ]

        self._emit_progress(
            stage="document_done",
            file_path=file_path,
            page=1,
            page_count=1,
            message="Plain text loaded directly",
            percent=100.0,
        )

        blocks = TextCleaner(fix_columns=False).clean(blocks)

        return self._make_doc(
            source_path=file_path,
            source_type="text",
            processing_mode="direct_text",
            blocks=blocks,
            page_count=1,
            rescue_used=False,
        )

    def _process_pdf(self, file_path: str) -> OCRDocument:
        self._emit_progress(
            stage="pdf_extract_text",
            file_path=file_path,
            message="Checking embedded PDF text",
        )

        pages_text = self.pdf_extractor.extract_embedded_text(file_path)

        if self.pdf_extractor.has_meaningful_text(pages_text):
            blocks = self.pdf_direct.extract_blocks(pages_text)
            self._emit_progress(
                stage="document_done",
                file_path=file_path,
                page=len(pages_text),
                page_count=len(pages_text),
                message="Embedded PDF text used directly",
                percent=100.0,
            )
            blocks = TextCleaner(fix_columns=False).clean(blocks)
            return self._make_doc(
                source_path=file_path,
                source_type="pdf",
                processing_mode="direct_text",
                blocks=blocks,
                page_count=len(pages_text),
                rescue_used=False,
            )

        self._emit_progress(
            stage="pdf_render_pages",
            file_path=file_path,
            message="Rendering PDF pages for OCR",
        )

        pages = self.pdf_extractor.render_pages(file_path)
        return self._process_page_images(
            source_path=file_path,
            source_type="pdf",
            pages=pages,
        )

    def _process_tiff(self, file_path: str) -> OCRDocument:
        frames = self.tiff_loader.load_all_frames(file_path)
        return self._process_page_images(
            source_path=file_path,
            source_type="tiff",
            pages=frames,
        )

    def _process_image(self, file_path: str) -> OCRDocument:
        image = self.img_loader.load(file_path)
        return self._process_page_images(
            source_path=file_path,
            source_type="image",
            pages=[image],
        )

    def _process_page_images(
        self,
        source_path: str,
        source_type: Literal["pdf", "tiff", "image"],
        pages: List[np.ndarray],
    ) -> OCRDocument:
        all_blocks: List[OCRBlock] = []
        any_rescue = False
        page_errors: List[str] = []
        total_pages = len(pages)

        self._emit_progress(
            stage="document_pages_start",
            file_path=source_path,
            page=0,
            page_count=total_pages,
            message="Starting page processing",
            percent=0.0,
        )

        for page_num, image in enumerate(pages, start=1):
            try:
                percent_before = ((page_num - 1) / max(total_pages, 1)) * 100.0
                self._emit_progress(
                    stage="page_start",
                    file_path=source_path,
                    page=page_num,
                    page_count=total_pages,
                    message=f"Processing page {page_num}/{total_pages}",
                    percent=percent_before,
                )

                page_blocks, rescue_used = self._process_page(image, page_num)

                if rescue_used:
                    any_rescue = True
                all_blocks.extend(page_blocks)

                percent_after = (page_num / max(total_pages, 1)) * 100.0
                self._emit_progress(
                    stage="page_done",
                    file_path=source_path,
                    page=page_num,
                    page_count=total_pages,
                    message=f"Finished page {page_num}/{total_pages}",
                    percent=percent_after,
                )

            except Exception as e:
                logger.exception("PAGE %d | failed during OCR: %s", page_num, e)
                page_errors.append(f"page {page_num}: {e}")

        if not all_blocks:
            details = "; ".join(page_errors[:5]) if page_errors else "unknown error"
            raise RuntimeError(
                f"OCR failed for all pages in {source_path}. Details: {details}"
            )

        all_blocks = merge_page_blocks([all_blocks])
        all_blocks = self._text_cleaner.clean(all_blocks)

        if page_errors:
            logger.warning(
                "Document %s processed with page errors: %s",
                source_path,
                " | ".join(page_errors[:10]),
            )

        self._emit_progress(
            stage="document_done",
            file_path=source_path,
            page=total_pages,
            page_count=total_pages,
            message="Document OCR complete",
            percent=100.0,
        )

        return self._make_doc(
            source_path=source_path,
            source_type=source_type,
            processing_mode="printed_ocr",
            blocks=all_blocks,
            page_count=total_pages,
            rescue_used=any_rescue,
        )


    def _process_page(
        self,
        image: "np.ndarray",
        page: int,
    ) -> "tuple[List[OCRBlock], bool]":
        try:
            if self._looks_like_two_columns(image):
                blocks, rescue = self._process_two_column_page(image, page)
                if blocks:
                    return blocks, rescue
        except Exception as exc:
            logger.debug("PAGE %d | two_column check failed: %s", page, exc)
    
        try:
            blocks, rescue = self._process_page_route(image, page)
            score = self.quality.score_blocks(blocks)
    
            accept_score = float(getattr(self.config, "route_feedback_min_score", 0.70))
            if blocks and score >= accept_score:
                return blocks, rescue
    
            logger.info(
                "PAGE %d | route result below accept threshold: score=%.4f < %.4f, "
                "trying last-resort text routes",
                page, score, accept_score,
            )
    
            LAST_RESORT_MARGIN = 0.05
            best_blocks = blocks if blocks else []
            best_score = score
            best_rescue = rescue
    
            for name, fn in [
                ("normal", self.normal_text_pipeline.process),
                ("weak", self.weak_text_pipeline.process),
            ]:
                try:
                    fb_blocks, _ = fn(image, page=page)
                    fb_score = self.quality.score_blocks(fb_blocks)
    
                    logger.info(
                        "PAGE %d | last_resort=%s | score=%.4f | blocks=%d",
                        page, name, fb_score, len(fb_blocks),
                    )
    
                    if fb_blocks and fb_score > best_score + LAST_RESORT_MARGIN:
                        best_blocks = fb_blocks
                        best_score = fb_score
                        best_rescue = True
    
                    if best_score >= accept_score:
                        break
    
                except Exception as exc:
                    logger.warning("PAGE %d | last_resort=%s failed: %s", page, name, exc)
    
            if best_blocks:
                return best_blocks, best_rescue
    
        except Exception as exc:
            logger.warning("PAGE %d | _process_page_route failed: %s", page, exc)
    
        raise RuntimeError(f"All OCR routes failed for page {page}")

    def _process_page_route(
        self,
        image: "np.ndarray",
        page: int,
    ) -> "tuple[List[OCRBlock], bool]":
        use_router = bool(getattr(self.config, "adaptive_routing", True))
        manual_pipeline = str(
            getattr(self.config, "manual_pipeline", "auto")
        ).strip().lower()
    
        if manual_pipeline != "auto":
            return self._run_manual_pipeline(manual_pipeline, image, page)
    
        if not use_router:
            if getattr(self.config, "fast_mode", True):
                return self.normal_text_pipeline.process(image, page=page)
            return self.weak_text_pipeline.process(image, page=page)
    
        analysis = self.analyzer.analyze(image, page=page)
    
        self._emit_progress(
            stage="page_analyzed",
            page=page,
            message=(
                f"contrast={analysis.effective_contrast:.3f}, "
                f"table_score={analysis.table_score:.3f}, "
                f"text_density={analysis.text_density:.3f}"
            ),
        )
    
        decision = self.route_selector.decide(analysis)
        initial_route = decision.route_name
        initial_engine = decision.preferred_engine
    
        if initial_route == "table":
            dense_text_override_thr = float(
                getattr(self.config, "table_guard_text_density_threshold", 0.11)
            )
            weak_contrast_thr = float(
                getattr(self.config, "table_guard_low_contrast_threshold", 0.20)
            )
    
            if (
                float(analysis.text_density) >= dense_text_override_thr
                and float(analysis.effective_contrast) <= weak_contrast_thr
            ):
                logger.info(
                    "PAGE %d | table guard: table -> weak_text | "
                    "table_score=%.3f | text_density=%.3f | contrast=%.3f",
                    page,
                    analysis.table_score,
                    analysis.text_density,
                    analysis.effective_contrast,
                )
                initial_route = "weak_text"
                initial_engine = "tesseract"
            else:
                logger.info(
                    "PAGE %d | table guard: table -> normal_text | "
                    "table_score=%.3f | text_density=%.3f | contrast=%.3f",
                    page,
                    analysis.table_score,
                    analysis.text_density,
                    analysis.effective_contrast,
                )
                initial_route = "normal_text"
                initial_engine = "tesseract"
    
        logger.info(
            "PAGE %d | initial_route=%s | engine=%s | reason=%s | "
            "contrast=%.3f | table_score=%.3f | text_density=%.3f | "
            "low_contrast=%s | ultra_faint=%s | dense=%s",
            page,
            initial_route,
            initial_engine,
            decision.reason,
            analysis.effective_contrast,
            analysis.table_score,
            analysis.text_density,
            analysis.is_low_contrast,
            analysis.is_ultra_faint,
            analysis.likely_dense_text,
        )
    
        self._emit_progress(
            stage="route_selected",
            page=page,
            route=initial_route,
            engine=initial_engine,
            message=decision.reason,
        )
    
        blocks, rescue_used = self._run_route(initial_route, image, page)
        main_score = self.quality.score_blocks(blocks)
        main_char_count = sum(len((b.text or "").strip()) for b in blocks)
        main_block_count = len(blocks)
    
        logger.info(
            "PAGE %d | initial_score=%.4f | chars=%d | blocks=%d | route=%s",
            page,
            main_score,
            main_char_count,
            main_block_count,
            initial_route,
        )
    
        self._emit_progress(
            stage="route_finished",
            page=page,
            route=initial_route,
            engine=initial_engine,
            message=f"score={main_score:.4f}, blocks={len(blocks)}",
        )
    
        accept_score = float(
            getattr(self.config, "route_feedback_min_score", 0.70)
        )
        if main_score >= accept_score:
            logger.info(
                "PAGE %d | accepted on first pass: score=%.4f >= %.4f",
                page,
                main_score,
                accept_score,
            )
            return blocks, rescue_used
    
        min_improvement = float(
            getattr(self.config, "route_feedback_min_improvement", 0.01)
        )
    
        tried_routes: set[str] = {initial_route}
        best_blocks = blocks
        best_score = main_score
        best_rescue = rescue_used
        best_char_count = main_char_count
        best_block_count = main_block_count
    
        for fallback_route in self._smart_fallback_order(initial_route, analysis):
            if fallback_route in tried_routes:
                continue
    
            if fallback_route == "surya" and not self._surya_enabled():
                continue
    
            if fallback_route == "surya":
                surya_score_thr = float(
                    getattr(self.config, "surya_skip_score_threshold", 0.40)
                )
                surya_chars_thr = int(
                    getattr(self.config, "surya_skip_char_threshold", 1700)
                )
                surya_blocks_thr = int(
                    getattr(self.config, "surya_skip_block_threshold", 30)
                )
    
                if (
                    best_score >= surya_score_thr
                    and best_char_count >= surya_chars_thr
                    and best_block_count >= surya_blocks_thr
                ):
                    logger.info(
                        "PAGE %d | skip surya: already sufficient score=%.4f chars=%d blocks=%d",
                        page,
                        best_score,
                        best_char_count,
                        best_block_count,
                    )
                    continue
    
            tried_routes.add(fallback_route)
            fallback_engine = "surya" if fallback_route == "surya" else "tesseract"
    
            self._emit_progress(
                stage="fallback_started",
                page=page,
                route=fallback_route,
                engine=fallback_engine,
                message=f"Escalating to {fallback_route} (current best score={best_score:.4f})",
            )
    
            try:
                fb_blocks, fb_rescue = self._run_route(fallback_route, image, page)
            except Exception as e:
                logger.warning("PAGE %d | fallback route=%s failed: %s", page, fallback_route, e)
                continue
    
            fb_score = self.quality.score_blocks(fb_blocks)
            fb_char_count = sum(len((b.text or "").strip()) for b in fb_blocks)
            fb_block_count = len(fb_blocks)
    
            logger.info(
                "PAGE %d | fallback=%s | score=%.4f | chars=%d | blocks=%d",
                page,
                fallback_route,
                fb_score,
                fb_char_count,
                fb_block_count,
            )
    
            self._emit_progress(
                stage="fallback_finished",
                page=page,
                route=fallback_route,
                engine=fallback_engine,
                message=f"score={fb_score:.4f}, blocks={len(fb_blocks)}",
            )
    
            if fb_score > best_score + min_improvement:
                best_blocks = fb_blocks
                best_score = fb_score
                best_rescue = True
                best_char_count = fb_char_count
                best_block_count = fb_block_count
    
            if best_score >= accept_score:
                logger.info(
                    "PAGE %d | escalation accepted at %s: %.4f -> %.4f",
                    page,
                    fallback_route,
                    main_score,
                    best_score,
                )
                break
    
        return best_blocks, best_rescue
        

    def _looks_like_two_columns(self, image: np.ndarray) -> bool:
        return False
        h, w = image.shape[:2]

        if w < 1000:
            return False

        ratio = w / max(h, 1)

        return ratio > 0.75
        

    def _process_two_column_page(
        self,
        image: np.ndarray,
        page: int,
    ) -> tuple[List[OCRBlock], bool]:
        h, w = image.shape[:2]

        split_x = w // 2
        overlap = int(w * 0.03)

        left_img = image[:, :split_x + overlap]
        right_img = image[:, split_x - overlap:]

        left_blocks, left_rescue = self._process_page_route(left_img, page)
        right_blocks, right_rescue = self._process_page_route(right_img, page)

        x_offset = split_x - overlap

        for block in right_blocks:
            bb = getattr(block, "bounding_box", None)
            if bb is not None:
                bb.x1 += x_offset
                bb.x2 += x_offset

        all_blocks = left_blocks + right_blocks

        for idx, block in enumerate(all_blocks, start=1):
            block.reading_order = idx
    
        if len(left_blocks) < 5 or len(right_blocks) < 5:
            return self._process_page_route(image, page)

        return all_blocks, bool(left_rescue or right_rescue)
    
    def _smart_fallback_order(
        self,
        initial_route: str,
        analysis: PageAnalysis,
    ) -> list[str]:
        surya_warranted = self._surya_enabled() and self._should_prefer_surya(analysis)

        if initial_route == "normal_text":
            order = ["weak_text"]
            if surya_warranted:
                order.append("surya")
            return order

        if initial_route == "weak_text":
            if surya_warranted:
                return ["surya"]
            return []

        if initial_route == "table":
            order = ["weak_text"]
            if surya_warranted:
                order.append("surya")
            return order

        if initial_route == "ultra_faint":
            if surya_warranted:
                return ["surya"]
            return []

        if initial_route == "surya":
            return ["weak_text"]

        order = ["weak_text"]
        if surya_warranted:
            order.append("surya")
        return order

    def _surya_enabled(self) -> bool:
        return self.surya is not None

    def _should_prefer_surya(self, analysis: PageAnalysis) -> bool:
        if not self._surya_enabled():
            return False

        if not bool(getattr(self.config, "force_surya_for_hard_pages", True)):
            return False

        contrast = float(getattr(analysis, "effective_contrast", 1.0) or 0.0)
        table_score = float(getattr(analysis, "table_score", 0.0) or 0.0)
        text_density = float(getattr(analysis, "text_density", 0.0) or 0.0)

        likely_dense = bool(getattr(analysis, "likely_dense_text", False))
        is_low_contrast = bool(getattr(analysis, "is_low_contrast", False))
        is_ultra_faint = bool(getattr(analysis, "is_ultra_faint", False))

        medium_low_contrast_thr = float(
            getattr(self.config, "surya_medium_low_contrast_threshold", 0.20)
        )
        dense_text_thr = float(
            getattr(self.config, "dense_text_density_threshold", 0.08)
        )
        high_table_thr = float(
            getattr(self.config, "surya_high_table_threshold", 0.58)
        )

        if is_ultra_faint:
            return True

        if is_low_contrast and likely_dense:
            return True

        if contrast <= medium_low_contrast_thr and text_density >= dense_text_thr:
            return True

        if contrast <= 0.22 and likely_dense:
            return True

        if contrast <= medium_low_contrast_thr and table_score >= high_table_thr:
            return True

        return False

    def _run_manual_pipeline(
        self,
        manual_pipeline: str,
        image: np.ndarray,
        page: int,
    ) -> tuple[List[OCRBlock], bool]:
        if manual_pipeline == "normal_text":
            return self.normal_text_pipeline.process(image, page=page)
        if manual_pipeline == "weak_text":
            return self.weak_text_pipeline.process(image, page=page)
        if manual_pipeline == "table":
            return self.table_pipeline.process(image, page=page)
        if manual_pipeline == "ultra_faint":
            return self.ultra_faint_pipeline.process(image, page=page)
        if manual_pipeline == "surya":
            if self.surya is None:
                raise RuntimeError("Surya OCR is not enabled in config.")
            return self.surya.extract_text(image, page=page), True
        return self.normal_text_pipeline.process(image, page=page)

    def _run_route(
        self,
        route_name: str,
        image: np.ndarray,
        page: int,
    ) -> tuple[List[OCRBlock], bool]:
        if route_name == "normal_text":
            return self.normal_text_pipeline.process(image, page=page)

        if route_name == "weak_text":
            if self.tesseract is None:
                return self.normal_text_pipeline.process(image, page=page)
            return self.weak_text_pipeline.process(image, page=page)

        if route_name == "table":
            if self.tesseract is None:
                return self.normal_text_pipeline.process(image, page=page)
            return self.table_pipeline.process(image, page=page)

        if route_name == "ultra_faint":
            if self.tesseract is None:
                return self.normal_text_pipeline.process(image, page=page)
            return self.ultra_faint_pipeline.process(image, page=page)

        if route_name == "surya":
            if self.surya is None:
                if self.tesseract is not None:
                    return self.weak_text_pipeline.process(image, page=page)
                return self.normal_text_pipeline.process(image, page=page)
            return self.surya.extract_text(image, page=page), True

        return self.normal_text_pipeline.process(image, page=page)

    def _make_doc(
        self,
        source_path: str,
        source_type: Literal["pdf", "tiff", "image", "text"],
        processing_mode: Literal[
            "direct_text", "printed_ocr", "handwritten_ocr", "mixed_ocr",
        ],
        blocks: List[OCRBlock],
        page_count: int,
        rescue_used: bool,
    ) -> OCRDocument:
        return OCRDocument(
            source_path=source_path,
            source_type=source_type,
            processing_mode=processing_mode,
            blocks=blocks,
            page_count=page_count,
            rescue_used=rescue_used,
        )