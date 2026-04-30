"""
cli/main.py
================================

"""

from __future__ import annotations

import argparse
import logging

from config import OCRConfig
from pipeline.adaptive_document_pipeline import AdaptiveDocumentPipeline
from postprocess.formatter import OCRFormatter


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="COMPLEX_OCR pipeline")
    parser.add_argument("input", nargs="?", help="Path to input file (omit with --ui)")
    parser.add_argument("--json",           action="store_true", help="Output JSON")
    parser.add_argument("--ui",             action="store_true", help="Launch Gradio UI")
    parser.add_argument("--ui-port",        type=int, default=7860)
    parser.add_argument("--ui-share",       action="store_true")
    parser.add_argument("--no-postcorrect", action="store_true")
    parser.add_argument("--handwriting",    action="store_true")
    parser.add_argument("--no-rescue",      action="store_true", help="Disable rescue path")
    parser.add_argument("--debug",          action="store_true")
    return parser


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        force=True,
    )

    args = build_parser().parse_args()

    if args.ui:
        from app.ui import launch
        launch(share=args.ui_share, port=args.ui_port)
        return

    if not args.input:
        build_parser().error("input is required unless --ui")

    config = OCRConfig(
        debug=args.debug,
        enable_postcorrect=not args.no_postcorrect,
        enable_handwriting_ocr=args.handwriting,
        enable_rescue_path=not args.no_rescue,
    )

    pipeline = AdaptiveDocumentPipeline(config)
    document = pipeline.run(args.input)

    if args.json:
        print(OCRFormatter.to_json(document))
    else:
        print(OCRFormatter.to_display_text(document))


if __name__ == "__main__":
    main()
