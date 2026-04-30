"""
search/indexer.py
==================
folder indexer with parallel processing and BM25 + vector search.

parallel_workers=2 roughly halves indexing time on CPU
set to 1 if there are memory errors (PaddleOCR uses ~1.5GB per worker)
"""

from __future__ import annotations

import importlib
import concurrent.futures
import hashlib
import json
import logging
from pathlib import Path
from typing import Any, Callable, Optional

from domain.schemas import OCRDocument

logger = logging.getLogger(__name__)

INDEX_FILENAME       = ".ocr_index.json"
PDFA_SUBFOLDER       = "pdfa_archive"
_SUMMARY_CHARS       = 2000

SUPPORTED_EXTENSIONS = {
    ".pdf", ".png", ".jpg", ".jpeg",
    ".tif", ".tiff", ".bmp", ".webp", ".txt",
}


def _doc_id(path: Path) -> str:
    return hashlib.md5(str(path.resolve()).encode()).hexdigest()


def _summary_text(doc: OCRDocument) -> str:
    parts, total = [], 0
    for b in sorted(doc.blocks, key=lambda b: (b.page, b.reading_order)):
        if not b.text.strip(): continue
        parts.append(b.text)
        total += len(b.text)
        if total >= _SUMMARY_CHARS: break
    return " ".join(parts)[:_SUMMARY_CHARS]


def _attach_metadata(doc: OCRDocument, fp: Path, root: Path) -> OCRDocument:
    resolved = fp.resolve()
    doc.source_path = str(resolved)
    doc.doc_id = doc.doc_id or _doc_id(fp)
    try:
        doc.title = doc.title or str(resolved.relative_to(root.resolve()))
    except ValueError:
        doc.title = doc.title or resolved.name
    try:
        doc.source_url = doc.source_url or resolved.as_uri()
    except Exception:
        pass
    return doc


def _export_pdfa(doc: OCRDocument, source_file: Path, pdfa_dir: Path) -> None:
    module = importlib.import_module("postprocess.archival.pdfa_writer")
    PDFAWriter = getattr(module, "PDFAWriter")

    out_path = str(pdfa_dir / (source_file.stem + "_ocr.pdf"))
    source_images = None
    ext = source_file.suffix.lower()

    try:
        if ext in {".tif", ".tiff"}:
            from doc_io.loaders.tiff_loader import TiffLoader
            source_images = TiffLoader().load_all_frames(str(source_file))
        elif ext in {".png", ".jpg", ".jpeg", ".bmp", ".webp"}:
            from doc_io.loaders.image_loader import ImageLoader
            source_images = [ImageLoader().load(str(source_file))]
    except Exception:
        source_images = None

    PDFAWriter().write(doc, out_path, source_images=source_images)


def _process_one(args: tuple) -> tuple[str, Optional[OCRDocument], Optional[str]]:
    file_path_str, config_dict = args
    try:
        from config import OCRConfig
        from pipeline.adaptive_document_pipeline import AdaptiveDocumentPipeline
        file_path = Path(file_path_str)
        cfg = OCRConfig(**config_dict)
        pipeline = AdaptiveDocumentPipeline(cfg)
        doc = pipeline.run(str(file_path))
        return file_path_str, doc, None
    except Exception as e:
        return file_path_str, None, str(e)


class FolderIndexer:
    def __init__(self, pipeline_factory: Callable, embedder=None):
        self._pipeline_factory = pipeline_factory
        self._embedder = embedder

    def build_index(
        self,
        folder: str,
        config,
        reuse: bool = True,
        export_pdfa: bool = False,
        progress_callback: Optional[Callable[[int, int, str], None]] = None,
    ) -> tuple[dict[str, Any], Any, Any]:
        from search.bm25_engine import BM25Index
        from search.semantic.vector_store import VectorStore

        folder_path  = Path(folder)
        index_file   = folder_path / INDEX_FILENAME
        bm25_index   = BM25Index()
        vector_store = VectorStore()

        if reuse and index_file.exists():
            logger.info("Loading existing index from %s", index_file)
            with open(index_file, encoding="utf-8") as f:
                keyword_index = json.load(f)
            bm25_index.load(str(folder_path))
            vector_store.load(str(folder_path))
            if keyword_index:
                return keyword_index, bm25_index, vector_store

        files = [
            p for p in sorted(folder_path.iterdir())
            if p.is_file()
            and p.suffix.lower() in SUPPORTED_EXTENSIONS
            and p.name != INDEX_FILENAME
        ]
        if not files:
            return {}, bm25_index, vector_store

        if export_pdfa:
            (folder_path / PDFA_SUBFOLDER).mkdir(exist_ok=True)

        kw_index: dict[str, Any] = {}
        n_workers = int(getattr(config, "parallel_workers", 1))

        if n_workers > 1:
            docs = self._process_parallel(files, config, n_workers, progress_callback)
        else:
            docs = self._process_sequential(files, config, progress_callback)

        for file_path, doc, err in docs:
            if err or doc is None:
                logger.warning("Failed: %s — %s", file_path.name, err)
                continue

            doc = _attach_metadata(doc, file_path, folder_path)
            doc_id = _doc_id(file_path)

            # Keyword index
            kw_index[str(file_path)] = {
                "doc_id":          doc_id,
                "source_path":     str(file_path),
                "source_type":     doc.source_type,
                "processing_mode": doc.processing_mode,
                "page_count":      doc.page_count,
                "rescue_used":     doc.rescue_used,
                "title":           doc.title or file_path.name,
                "blocks": [
                    {
                        "text":           b.text,
                        "confidence":     b.confidence,
                        "page":           b.page,
                        "reading_order":  b.reading_order,
                        "is_handwritten": b.is_handwritten,
                        "bounding_box": (
                            {"x1": b.bounding_box.x1, "y1": b.bounding_box.y1,
                             "x2": b.bounding_box.x2, "y2": b.bounding_box.y2}
                            if b.bounding_box else None
                        ),
                    }
                    for b in doc.blocks if b.text.strip()
                ],
            }

            bm25_index.add_document(doc)

            if self._embedder is not None:
                summary = _summary_text(doc)
                vector  = self._embedder.embed_text(summary)
                vector_store.add(
                    doc_id=doc_id, source_path=str(file_path),
                    title=doc.title or file_path.name,
                    page_count=doc.page_count,
                    processing_mode=doc.processing_mode,
                    rescue_used=doc.rescue_used,
                    summary_text=summary, vector=vector,
                )

            if export_pdfa:
                _export_pdfa(doc, file_path, folder_path / PDFA_SUBFOLDER)

        bm25_index.build()

        with open(index_file, "w", encoding="utf-8") as f:
            json.dump(kw_index, f, ensure_ascii=False, indent=2)

        bm25_index.save(str(folder_path))

        if self._embedder is not None:
            vector_store.save(str(folder_path))

        logger.info(
            "Index built: %d docs, %d BM25 blocks, %d vectors",
            len(kw_index), len(bm25_index._entries), len(vector_store),
        )
        return kw_index, bm25_index, vector_store

    def _process_sequential(
        self,
        files: list[Path],
        config,
        progress_callback,
    ) -> list[tuple[Path, Optional[OCRDocument], Optional[str]]]:
        results = []
        pipeline = self._pipeline_factory(config)
        for i, file_path in enumerate(files):
            if progress_callback:
                progress_callback(i, len(files), file_path.name)
            try:
                doc = pipeline.run(str(file_path))
                results.append((file_path, doc, None))
            except Exception as e:
                results.append((file_path, None, str(e)))
        return results

    def _process_parallel(
        self,
        files: list[Path],
        config,
        n_workers: int,
        progress_callback,
    ) -> list[tuple[Path, Optional[OCRDocument], Optional[str]]]:
        results: list[tuple[Path, Optional[OCRDocument], Optional[str]]] = []
        done = 0

        def _worker(file_path: Path):
            pipeline = self._pipeline_factory(config)
            try:
                doc = pipeline.run(str(file_path))
                return file_path, doc, None
            except Exception as e:
                return file_path, None, str(e)

        with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as executor:
            futures = {executor.submit(_worker, fp): fp for fp in files}
            for future in concurrent.futures.as_completed(futures):
                done += 1
                fp = futures[future]
                if progress_callback:
                    progress_callback(done - 1, len(files), fp.name)
                try:
                    results.append(future.result())
                except Exception as e:
                    results.append((fp, None, str(e)))

        return results