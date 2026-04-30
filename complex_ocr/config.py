from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass(slots=True)
class OCRConfig:
    # CORE PIPELINE CONTROL
    manual_pipeline: str = "auto"
    adaptive_routing: bool = True
    fast_mode: bool = False

    enable_tesseract_ocr: bool = True
    enable_surya_ocr: bool = True
    force_surya_for_hard_pages: bool = True
    enable_postcorrect: bool = False
    enable_rescue_path: bool = True
    enable_handwriting_ocr: bool = False
    enable_line_repair: bool = False

    # HARDWARE
    use_gpu: bool = False
    parallel_workers: int = 2

    # LANGUAGE
    printed_lang: str = "cyrillic"
    tesseract_lang: str = "rus+kaz"     
    arabic_lang: str = "ar"

    # GENERAL
    debug: bool = True
    min_confidence: float = 0.02

    # PDF
    pdf_dpi: int = 550
    poppler_path: Optional[str] = r"C:\poppler\Library\bin"
    pdf_min_chars: int = 40
    pdf_min_alpha_ratio: float = 0.55
    pdf_min_avg_token_len: float = 2.2

    # TESSERACT OCR
    tesseract_cmd: Optional[str] = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
    tesseract_default_psm: int = 6
    tesseract_default_oem: int = 3

    # SURYA OCR
    surya_cmd: str = "surya_ocr"
    surya_task_name: str = "ocr_with_boxes"
    surya_disable_math: bool = True

    # Speed/invocation control
    surya_max_side: int = 2600
    surya_skip_if_good_tesseract: bool = True
    surya_skip_score_threshold: float = 0.40
    surya_skip_char_threshold: int = 1600

    # Early stop after first successful language pass
    surya_early_stop_blocks: int = 25
    surya_early_stop_chars: int = 1200

    # Routing policy
    surya_low_contrast_threshold: float = 0.14
    surya_medium_low_contrast_threshold: float = 0.20
    surya_high_table_threshold: float = 0.60
    surya_min_char_threshold: int = 1200
    surya_min_block_threshold: int = 25

    surya_candidate_routes: tuple[str, ...] = ("weak_text", "ultra_faint")
    surya_contrast_threshold: float = 0.14
    surya_retry_score_threshold: float = 0.58
    surya_retry_min_improvement: float = 0.02

    # POST-CORRECTION
    postcorrect_fuzzy_threshold: int = 90
    postcorrect_skip_if_conf_above: float = 0.86

    # OCR-FREE PAGE ANALYSIS / ROUTING
    faded_contrast_threshold: float = 0.18
    ultra_faint_contrast_threshold: float = 0.11
    dense_text_density_threshold: float = 0.08

    table_score_threshold: float = 0.65
    column_gutter_threshold: float = 0.60

    # route feedback after first route result
    route_feedback_enabled: bool = True
    route_feedback_min_score: float = 0.70
    route_feedback_min_improvement: float = 0.01

    # NORMAL ROUTE
    normal_accept_score: float = 0.82
    normal_text_upscale: float = 1.15
    normal_text_min_short_side: int = 1300

    # WEAK ROUTE
    weak_accept_score: float = 0.78
    weak_text_upscale: float = 1.35
    weak_text_min_short_side: int = 1500
    weak_body_margin: int = 0

    # TABLE ROUTE
    table_accept_score: float = 0.76
    table_row_min_improvement: float = 0.02
    table_row_min_width_ratio: float = 0.18
    table_row_min_height: int = 14
    table_row_pad_x: int = 6
    table_row_pad_y: int = 4
    table_min_text_len: int = 2
    table_min_confidence: float = 0.20
    table_min_box_width: int = 10
    table_max_box_width_ratio: float = 0.98

    # ULTRA-FAINT ROUTE
    ultra_faint_upscale: float = 1.7
    ultra_faint_min_short_side: int = 1800
    ultra_faint_surya_accept_score: float = 0.62
    ultra_faint_tesseract_accept_score: float = 0.60

    # FAST/THROUGHPUT
    fast_mode_max_size: int = 2200
    max_rescue_variants: int = 2

    # MERGING/LAYOUT HELPERS
    merge_line_threshold: int = 18
    y_threshold: int = 12
    x_cluster_threshold: int = 45
    max_columns: int = 6

    route_force_robust_contrast: float = 0.13
    route_force_fast_contrast: float = 0.22
    route_probe_max_side: int = 1100
    route_probe_score_threshold: float = 0.66
    route_probe_min_chars: int = 18

    baseline_accept_score: float = 0.82
    tiff_accept_score: float = 0.85
    low_quality_threshold: float = 0.55
    faded_ocr_quality_trigger: float = 0.62
    rescue_margin: float = 0.02

    robust_stop_score: float = 0.80
    robust_block_score_threshold: float = 0.68
    robust_enable_block_fallback: bool = False
    robust_max_blocks: int = 12
    robust_min_improvement: float = 0.02

    trocr_model_id: Optional[str] = "DGurgurov/cyrillic_trocr"
    trocr_min_crop_height: int = 20
    full_page_handwriting_trigger: float = 0.30

    max_rescue_blocks_per_page: int = 8
    search_mode: str = "morph"

    weak_doc_tesseract_primary: bool = True
    weak_doc_skip_secondary_if_score_above: float = 0.28
    weak_doc_min_line_ratio: float = 0.70
    weak_doc_min_char_ratio: float = 0.78

    min_block_area: int = 1200