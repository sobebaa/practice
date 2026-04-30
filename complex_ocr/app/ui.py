"""
app/ui.py
================================
local interface
"""


from __future__ import annotations

from typing import Optional, Literal, Any

import base64
import difflib
import json
import html
import io
import logging
import re
import tempfile
from pathlib import Path
from typing import Optional

import numpy as np

from pipeline.progress import TerminalProgressPrinter

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {
    ".pdf", ".png", ".jpg", ".jpeg",
    ".tif", ".tiff", ".bmp", ".webp", ".txt",
}

# CSS

APP_CSS = """
@import url('https://fonts.googleapis.com/css2?family=DM+Serif+Display:ital@0;1&family=DM+Sans:ital,opsz,wght@0,9..40,300;0,9..40,400;0,9..40,500;0,9..40,600;1,9..40,300&display=swap');

:root, .gradio-container {
    --cream:     #faf8f5;
    --paper:     #f3f0eb;
    --white:     #ffffff;
    --border:    #e4e0d9;
    --border-md: #ccc8c0;
    --ink:       #1a1714;
    --ink-2:     #3d3935;
    --ink-3:     #7a7168;
    --ink-4:     #b0a89f;
    --accent:    #3b6ef5;
    --accent-bg: #eef3ff;
    --amber:     #d97706;
    --amber-lt:  #fef3c7;
    --amber-sel: #fde68a;
    --green:     #059669;
    --red-lt:    #fef2f2;
    --shadow-sm: 0 1px 3px rgba(26,23,20,.06), 0 1px 2px rgba(26,23,20,.03);
    --shadow-md: 0 4px 16px rgba(26,23,20,.09), 0 2px 6px rgba(26,23,20,.05);
    --r:         9px;
    --r-lg:      13px;

    --body-background-fill:               var(--cream)  !important;
    --background-fill-primary:            var(--cream)  !important;
    --background-fill-secondary:          var(--paper)  !important;
    --block-background-fill:              var(--white)  !important;
    --block-border-color:                 var(--border) !important;
    --block-border-width:                 1px           !important;
    --block-label-background-fill:        var(--white)  !important;
    --block-label-border-color:           var(--border) !important;
    --block-label-text-color:             var(--ink-3)  !important;
    --block-title-text-color:             var(--ink-2)  !important;
    --border-color-accent:                var(--accent) !important;
    --border-color-primary:               var(--border) !important;
    --body-text-color:                    var(--ink)    !important;
    --body-text-color-subdued:            var(--ink-3)  !important;
    --input-background-fill:              var(--white)  !important;
    --input-border-color:                 var(--border) !important;
    --input-border-color-focus:           var(--accent) !important;
    --input-placeholder-color:            var(--ink-4)  !important;
    --panel-background-fill:              var(--paper)  !important;
    --panel-border-color:                 var(--border) !important;
    --section-header-text-color:          var(--ink-2)  !important;
    --checkbox-background-color:          var(--white)  !important;
    --checkbox-background-color-selected: var(--ink)    !important;
    --checkbox-border-color:              var(--border-md) !important;
    --checkbox-border-color-selected:     var(--ink)    !important;
    --button-primary-background-fill:         var(--ink) !important;
    --button-primary-background-fill-hover:   #2e2a27   !important;
    --button-primary-text-color:              #ffffff   !important;
    --button-secondary-background-fill:       var(--white) !important;
    --button-secondary-background-fill-hover: var(--paper) !important;
    --button-secondary-text-color:            var(--ink-2) !important;
    --button-secondary-border-color:          var(--border-md) !important;
}

*, *::before, *::after { box-sizing: border-box; }
body, .gradio-container,
.gradio-container > .main,
.gradio-container > .main > .wrap {
    background: var(--cream) !important;
    color: var(--ink) !important;
    font-family: 'DM Sans', system-ui, sans-serif !important;
    -webkit-font-smoothing: antialiased;
}
footer { display: none !important; }

.gradio-container .block,
.gradio-container .form,
.gradio-container .gap,
.gradio-container .container,
.gradio-container .panel {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    padding: 0 !important;
}

/* Shell */
#ocr-shell {
    max-width: 1520px !important;
    margin: 0 auto !important;
    padding: 24px 22px 56px !important;
}

/* Header */
.hero-wrap {
    padding-bottom: 18px;
    margin-bottom: 22px;
    border-bottom: 1.5px solid var(--border);
    display: flex;
    align-items: baseline;
    gap: 16px;
    flex-wrap: wrap;
}
.hero-wrap h1 {
    font-family: 'DM Serif Display', Georgia, serif !important;
    font-size: 30px !important;
    font-weight: 400 !important;
    letter-spacing: -0.02em !important;
    color: var(--ink) !important;
    margin: 0 !important;
    line-height: 1.12 !important;
}
.hero-sub {
    font-size: 13px;
    color: var(--ink-3);
    font-weight: 300;
    margin: 0 !important;
}

/* Inputs & buttons */
.gradio-container input[type="text"],
.gradio-container input[type="number"],
.gradio-container textarea {
    background: var(--white) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--r) !important;
    color: var(--ink) !important;
    font-family: 'DM Sans', sans-serif !important;
    font-size: 13.5px !important;
    padding: 8px 11px !important;
    transition: border-color .15s, box-shadow .15s !important;
    box-shadow: var(--shadow-sm) !important;
}
.gradio-container input:focus, .gradio-container textarea:focus {
    border-color: var(--accent) !important;
    box-shadow: 0 0 0 3px rgba(59,110,245,.13) !important;
    outline: none !important;
}
.gradio-container label > span,
.gradio-container .label-wrap > span,
.gradio-container .block-label span {
    font-size: 12px !important;
    font-weight: 500 !important;
    color: var(--ink-3) !important;
    letter-spacing: 0.01em !important;
}
.gradio-container button {
    font-family: 'DM Sans', sans-serif !important;
    font-size: 13px !important;
    font-weight: 500 !important;
    border-radius: var(--r) !important;
    padding: 8px 16px !important;
    cursor: pointer !important;
    transition: all .15s !important;
}
.gradio-container .tab-nav {
    background: transparent !important;
    border-bottom: 1.5px solid var(--border) !important;
    padding: 0 !important;
    gap: 2px !important;
    margin-bottom: 18px !important;
}
.gradio-container .tab-nav button {
    background: transparent !important;
    border: none !important;
    border-radius: 0 !important;
    border-bottom: 2px solid transparent !important;
    color: var(--ink-3) !important;
    font-size: 13px !important;
    padding: 8px 16px !important;
    margin-bottom: -1.5px !important;
    box-shadow: none !important;
}
.gradio-container .tab-nav button.selected,
.gradio-container .tab-nav button[aria-selected="true"] {
    color: var(--ink) !important;
    border-bottom-color: var(--ink) !important;
}

/* Status bar */
.status-md {
    background: var(--paper) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--r) !important;
    padding: 8px 13px !important;
    font-size: 13px !important;
    color: var(--ink-2) !important;
}
.status-md p { margin: 0 !important; }

/* Loading spinner */
.loading-card {
    background: var(--white);
    border: 1px solid var(--border);
    border-radius: var(--r-lg);
    padding: 60px 20px;
    text-align: center;
    box-shadow: var(--shadow-sm);
}
.spinner {
    display: inline-block;
    width: 28px; height: 28px;
    border: 3px solid var(--border);
    border-top-color: var(--ink);
    border-radius: 50%;
    animation: spin .75s linear infinite;
    margin-bottom: 12px;
}
@keyframes spin { to { transform: rotate(360deg); } }
.loading-card .lc-title { font-size: 14px; font-weight: 500; color: var(--ink-2); margin: 0 0 4px; }
.loading-card .lc-file  { font-size: 13px; color: var(--ink-3); margin: 0; }

/* Upload toolbar */
.upload-toolbar {
    display: flex !important;
    gap: 12px !important;
    align-items: stretch !important;
    margin-bottom: 14px !important;
}
.upload-toolbar > * { min-width: 0 !important; }


.gradio-container .upload-container,
.gradio-container [data-testid="file"],
.gradio-container [data-testid="file-upload"],
.gradio-container .file-preview,
.gradio-container .file-preview-holder,
.gradio-container .uploader {
    background: var(--white) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--r) !important;
    box-shadow: var(--shadow-sm) !important;
}

.gradio-container .upload-container *,
.gradio-container [data-testid="file"] *,
.gradio-container [data-testid="file-upload"] *,
.gradio-container .file-preview *,
.gradio-container .file-preview-holder *,
.gradio-container .uploader * {
    color: var(--ink) !important;
    background-color: transparent !important;
}

/* File name row specifically - light paper background, visible text */
.gradio-container [class*="file-preview"],
.gradio-container [class*="filePreview"],
.gradio-container [class*="fileName"],
.gradio-container [class*="file-name"],
.gradio-container [class*="filename"],
.gradio-container [class*="file_name"],
.gradio-container [class*="upload-text"],
.gradio-container [class*="uploadText"] {
    background: var(--paper) !important;
    color: var(--ink) !important;
    border-color: var(--border) !important;
}

/* SVG icons inside file components */
.gradio-container .upload-container svg,
.gradio-container [data-testid="file"] svg,
.gradio-container [data-testid="file-upload"] svg {
    fill: var(--ink-3) !important;
    color: var(--ink-3) !important;
}

/* The drop zone/upload button area */
.gradio-container .upload-container label,
.gradio-container [data-testid="file"] label,
.gradio-container [data-testid="file-upload"] label {
    background: var(--white) !important;
    color: var(--ink-3) !important;
    border-color: var(--border) !important;
    cursor: pointer !important;
}

/* OCR editor sizing */
#ocr-text-editor textarea {
    font-size: 14.5px !important;
    line-height: 1.72 !important;
    padding: 12px 14px !important;
    color: var(--ink-2) !important;
}
#ocr-text-editor label > span,
#ocr-text-editor .block-label span {
    font-size: 12px !important;
}

/* Two-panel layout */
.main-panels {
    display: flex !important;
    gap: 14px !important;
    align-items: flex-start !important;
    width: 100% !important;
}
.panel-doc  { flex: 0 0 46% !important; max-width: 46% !important; }
.panel-text { flex: 1 1 0 !important; min-width: 0 !important; }

/* Panel card shell */
.panel-shell {
    background: var(--white);
    border: 1px solid var(--border);
    border-radius: var(--r-lg);
    box-shadow: var(--shadow-sm);
    overflow: hidden;
    display: flex;
    flex-direction: column;
}
.panel-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 9px 14px;
    border-bottom: 1px solid var(--border);
    background: var(--paper);
    flex-shrink: 0;
}
.panel-label {
    font-size: 11px;
    font-weight: 600;
    letter-spacing: .06em;
    text-transform: uppercase;
    color: var(--ink-3);
}
.panel-meta {
    font-size: 11.5px;
    color: var(--ink-4);
}
.panel-body {
    padding: 14px;
    overflow-y: auto;
    max-height: 74vh;
    flex: 1;
}
.panel-body-flush {
    overflow-y: auto;
    max-height: 74vh;
    flex: 1;
}

/* Document viewer */
.doc-img-wrap img {
    width: 100%;
    display: block;
    border-radius: 6px;
    border: 1px solid var(--border);
}
.doc-empty {
    padding: 80px 20px;
    text-align: center;
    color: var(--ink-4);
    font-size: 14px;
    line-height: 1.6;
}
.doc-empty-icon {
    font-size: 40px;
    display: block;
    margin-bottom: 12px;
    opacity: .4;
}

/* OCR text rendering */
.ocr-text-body {
    font-size: 14px;
    line-height: 1.82;
    color: var(--ink-2);
    font-family: 'DM Sans', sans-serif;
}
.ocr-page-section { margin-bottom: 18px; }
.ocr-page-label {
    font-size: 10.5px;
    font-weight: 600;
    letter-spacing: .07em;
    text-transform: uppercase;
    color: var(--ink-4);
    padding: 6px 0 6px;
    border-top: 1px solid var(--border);
    margin-bottom: 10px;
}
.ocr-page-section:first-child .ocr-page-label { border-top: none; padding-top: 0; }
.ocr-text-block { margin-bottom: 8px; }
.ocr-text-block:last-child { margin-bottom: 0; }

/* Suspicious words */
.sw {
    cursor: pointer;
    border-radius: 3px;
    border-bottom: 2px solid #f59e0b;
    padding: 0 1px;
    transition: background .1s;
}
.sw:hover { background: var(--amber-lt); }
.sw.sw-active {
    background: var(--amber-sel) !important;
    border-bottom-color: var(--amber);
}

/* Search highlights — bright yellow so hits are unmissable */
.ocr-text-body mark,
.search-full-view mark {
    background: #ffe066 !important;
    color: #1a1a00 !important;
    padding: 0 3px;
    border-radius: 3px;
    border-bottom: 2px solid #f59e0b !important;
    font-weight: 600 !important;
}
mark.first-hit {
    outline: 2px solid #f59e0b;
    outline-offset: 1px;
}
.search-full-view {
    font-size: 14px;
    line-height: 1.85;
    color: var(--ink-2);
    font-family: 'DM Sans', sans-serif;
    white-space: pre-wrap;
    word-break: break-word;
}
.search-full-view .ocr-page-label {
    font-size: 10.5px;
    font-weight: 600;
    letter-spacing: .07em;
    text-transform: uppercase;
    color: var(--ink-4);
    padding: 6px 0 6px;
    border-top: 1px solid var(--border);
    margin-bottom: 10px;
    display: block;
}
.search-full-view .ocr-text-block {
    margin-bottom: 8px;
}
.search-hit-banner {
    font-size: 11.5px;
    color: var(--ink-3);
    background: var(--paper);
    border-bottom: 1px solid var(--border);
    padding: 7px 14px;
    display: flex;
    align-items: center;
    gap: 8px;
}
.search-hit-badge {
    background: #ffe066;
    color: #7a5200;
    border-radius: 10px;
    padding: 1px 9px;
    font-weight: 700;
    font-size: 11px;
}

/* Search bar in text panel */
.search-bar-wrap {
    display: flex;
    gap: 8px;
    align-items: flex-end;
    padding: 10px 14px 0;
    flex-wrap: wrap;
    border-bottom: 1px solid var(--border);
    background: var(--paper);
}

/* Correction panel */
.correction-panel {
    margin-top: 12px;
    background: var(--white);
    border: 1px solid var(--border);
    border-radius: var(--r-lg);
    box-shadow: var(--shadow-sm);
    overflow: hidden;
}
.corr-head {
    display: flex;
    align-items: center;
    gap: 14px;
    padding: 10px 16px;
    background: var(--paper);
    border-bottom: 1px solid var(--border);
}
.corr-head-label {
    font-size: 11px;
    font-weight: 600;
    letter-spacing: .06em;
    text-transform: uppercase;
    color: var(--ink-3);
}
.corr-head-status {
    font-size: 12.5px;
    color: var(--ink-3);
}
.corr-head-progress {
    margin-left: auto;
    font-size: 12px;
    color: var(--ink-4);
    font-variant-numeric: tabular-nums;
}
.corr-body {
    display: grid;
    grid-template-columns: 220px 1fr;
    gap: 14px;
    padding: 14px 16px;
    align-items: start;
}
.corr-crop-card {
    background: var(--cream);
    border: 1px solid var(--border);
    border-radius: 10px;
    overflow: hidden;
    min-height: 60px;
}
.corr-crop-card img {
    width: 100%;
    display: block;
}
.corr-crop-empty {
    padding: 24px 12px;
    text-align: center;
    font-size: 12px;
    color: var(--ink-4);
}
.corr-right { display: flex; flex-direction: column; gap: 10px; }
.corr-ctx {
    font-size: 13.5px;
    line-height: 1.72;
    color: var(--ink-2);
    background: var(--cream);
    border: 1px solid var(--border);
    border-radius: 9px;
    padding: 10px 13px;
    min-height: 48px;
}
.corr-ctx .hit {
    background: var(--amber-sel);
    border-radius: 3px;
    padding: 0 3px;
    font-weight: 500;
    border-bottom: 2px solid var(--amber);
}
.corr-footer {
    display: flex;
    gap: 8px;
    align-items: center;
    padding: 10px 16px 12px;
    border-top: 1px solid var(--border);
    background: var(--paper);
    flex-wrap: wrap;
}
.corr-footer .spacer { flex: 1; }
.corr-all-done {
    padding: 24px;
    text-align: center;
    font-size: 14px;
    color: var(--green);
    font-weight: 500;
}
.corr-empty {
    padding: 24px;
    text-align: center;
    font-size: 13.5px;
    color: var(--ink-4);
}

/* Divider  */
.divider { height: 1px; background: var(--border); margin: 16px 0; }

/* Responsive */
@media (max-width: 1040px) {
    .main-panels { flex-direction: column !important; }
    .panel-doc, .panel-text { flex: none !important; max-width: 100% !important; width: 100% !important; }
    .corr-body { grid-template-columns: 1fr; }
    .corr-crop-card { max-width: 340px; }
}
"""

# Regex
_WORD_RE = re.compile(r"[A-Za-zА-Яа-яӘәҒғҚқҢңӨөҰұҮүҺһІіЁё0-9]+")

# JS injected once into the page
_BRIDGE_JS = """
<script>
(function(){
    if (window.__ocrBridgeInit) return;
    window.__ocrBridgeInit = true;
    window.selectReviewItem = function(ri) {
        var ta = document.querySelector('#wc-signal textarea');
        if (!ta) return;
        try {
            var s = Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype,'value').set;
            s.call(ta, '' + ri);
        } catch(e) { ta.value = '' + ri; }
        ta.dispatchEvent(new Event('input',  {bubbles:true}));
        ta.dispatchEvent(new Event('change', {bubbles:true}));
    };
})();
</script>
"""

#  TEXT HELPERS

def _hl(text: str, first_anchor: bool = False) -> str:
    """Convert [[word]] markers to <mark>. Keeps old calls compatible."""
    parts = re.split(r"\[\[(.*?)\]\]", text or "")
    out = []
    first_hit_done = False
    for i, part in enumerate(parts):
        if i % 2 == 0:
            out.append(html.escape(part))
        else:
            word = html.escape(part)
            if first_anchor and not first_hit_done:
                out.append(f'<mark id="first-search-hit" class="first-hit">{word}</mark>')
                first_hit_done = True
            else:
                out.append(f"<mark>{word}</mark>")
    return "".join(out)


def _normalize_word(word: str) -> str:
    pat = r"^[^\wА-Яа-яӘәҒғҚқҢңӨөҰұҮүҺһІіЁё]+|[^\wА-Яа-яӘәҒғҚқҢңӨөҰұҮүҺһІіЁё]+$"
    return re.sub(pat, "", (word or "").lower())


def _looks_suspicious_word(word: str) -> bool:
    w  = (word or "").strip()
    nw = _normalize_word(w)
    if not nw or len(nw) <= 2:
        return False
    letters = sum(c.isalpha()  for c in nw)
    digits  = sum(c.isdigit()  for c in nw)
    weird   = sum(not c.isalnum() for c in w)
    if weird >= max(2, len(w) // 3):            return True
    if letters == 0 and digits == 0:           return True
    if len(nw) >= 4 and len(set(nw)) == 1:     return True
    if re.search(r"(.)\1\1\1", nw):            return True
    if re.search(r"[A-Za-z]{2,}[А-Яа-яӘәҒғҚқҢңӨөҰұҮүҺһІіЁё]{2,}", nw): return True
    if re.search(r"[А-Яа-яӘәҒғҚқҢңӨөҰұҮүҺһІіЁё]{2,}[A-Za-z]{2,}", nw): return True
    if letters >= 4:
        vowels = "аеёиоуыэюяәіөүұaeyuio"
        if not any(c in vowels for c in nw):   return True
    return False


def _replace_span(text: str, start: int, end: int, replacement: str) -> str:
    return (text or "")[:start] + (replacement or "") + (text or "")[end:]


def _safe_name(path_str: str) -> str:
    try:   return Path(path_str).name
    except Exception: return path_str


#  GRADIO UPDATE HELPERS

def _su(msg: str = "", vis: bool = True):
    import gradio as gr
    m = (msg or "").strip()
    return gr.update(value=m, visible=vis and bool(m))


def _hu(content: str = "", vis: bool = True):
    import gradio as gr
    c = (content or "").strip()
    return gr.update(value=c, visible=vis and bool(c))


def _fu(path=None):
    import gradio as gr
    return gr.update(value=path, visible=bool(path))


def _ru(choices=None, value=None, vis: bool = True):
    import gradio as gr
    return gr.update(choices=choices or [], value=value, visible=vis and bool(choices))


#  LOADING HTML

def _loading_html(filename: str = "") -> str:
    fname = (
        f"<p class='lc-file'>{html.escape(filename)}</p>"
        if filename else ""
    )
    return (
        "<div class='panel-shell' style='min-height:400px'>"
        "<div class='panel-body' style='display:flex;align-items:center;justify-content:center;min-height:380px'>"
        "<div class='loading-card'>"
        "<div class='spinner'></div>"
        "<p class='lc-title'>Выполняется OCR…</p>"
        f"{fname}"
        "</div>"
        "</div></div>"
    )


#  IMAGE/DOCUMENT PREVIEW HELPERS

def _ndarray_to_b64(image: np.ndarray, max_h: int = 1600) -> str:
    from PIL import Image

    resample_lanczos = Image.Resampling.LANCZOS

    if image.ndim == 2:
        pil = Image.fromarray(image)
    elif image.shape[2] == 4:
        pil = Image.fromarray(image[:, :, :3][:, :, ::-1])
    else:
        pil = Image.fromarray(image[:, :, ::-1])

    if pil.height > max_h:
        r = max_h / pil.height
        pil = pil.resize((int(pil.width * r), max_h), resample_lanczos)

    buf = io.BytesIO()
    pil.save(buf, format="PNG", optimize=True)
    return base64.b64encode(buf.getvalue()).decode()

def _panel_empty_doc() -> str:
    return (
        "<div class='panel-shell' style='min-height:420px'>"
        "<div class='panel-head'>"
        "<span class='panel-label'>Оригинал</span>"
        "</div>"
        "<div class='panel-body'>"
        "<div class='doc-empty'>"
        "<span class='doc-empty-icon'>📄</span>"
        "Загрузите файл и запустите OCR,<br>чтобы увидеть документ"
        "</div>"
        "</div></div>"
    )


def _panel_empty_text() -> str:
    return (
        "<div class='panel-shell' style='min-height:420px'>"
        "<div class='panel-head'>"
        "<span class='panel-label'>Текст OCR</span>"
        "</div>"
        "<div class='panel-body'>"
        "<div class='doc-empty'>"
        "<span class='doc-empty-icon'>📝</span>"
        "Здесь появится распознанный текст"
        "</div>"
        "</div></div>"
    )


def _page_to_b64_from_file(source_path: str, page: int = 1) -> Optional[str]:
    try:
        path = Path(source_path).expanduser().resolve()
        ext  = path.suffix.lower()

        if ext == ".pdf":
            try:
                import fitz
                with fitz.open(str(path)) as pdf:
                    idx = max(0, min(page - 1, pdf.page_count - 1))
                    pix = pdf.load_page(idx).get_pixmap(
                        matrix=fitz.Matrix(1.8, 1.8), alpha=False
                    )
                    return base64.b64encode(pix.tobytes("png")).decode()
            except Exception:
                return None

        if ext in {".png", ".jpg", ".jpeg", ".webp", ".bmp"}:
            from PIL import Image
            with Image.open(str(path)) as img:
                img = img.convert("RGB")
                img.thumbnail((1400, 1800))
                buf = io.BytesIO()
                img.save(buf, format="PNG", optimize=True)
                return base64.b64encode(buf.getvalue()).decode()

        if ext in {".tif", ".tiff"}:
            from PIL import Image, ImageSequence
            with Image.open(str(path)) as img:
                frames = list(ImageSequence.Iterator(img))
                frame  = frames[min(page - 1, len(frames) - 1)].convert("RGB")
                frame.thumbnail((1400, 1800))
                buf = io.BytesIO()
                frame.save(buf, format="PNG", optimize=True)
                return base64.b64encode(buf.getvalue()).decode()

    except Exception as e:
        logger.debug("Page render failed: %s", e)
    return None


def _doc_panel_html(
    data_b64: Optional[str],
    label: str = "Оригинал",
    sublabel: str = "",
    page_num: int = 1,
    total_pages: int = 1,
) -> str:
    sub_html = (
        f"<span class='panel-meta'>Стр. {page_num} / {total_pages}</span>"
        if total_pages > 1 else
        (f"<span class='panel-meta'>{html.escape(sublabel)}</span>" if sublabel else "")
    )
    if data_b64:
        body = f"<div class='doc-img-wrap'><img src='data:image/png;base64,{data_b64}' /></div>"
    else:
        body = (
            "<div class='doc-empty'>"
            "<span class='doc-empty-icon'>🖼</span>"
            "Предпросмотр недоступен"
            "</div>"
        )
    return (
        "<div class='panel-shell'>"
        "<div class='panel-head'>"
        f"<span class='panel-label'>{html.escape(label)}</span>"
        f"{sub_html}"
        "</div>"
        "<div class='panel-body-flush' style='padding:14px'>"
        f"{body}"
        "</div></div>"
    )


def _doc_panel_with_highlight(
    images: list,
    page: int,
    bbox,
    total_pages: int = 1,
) -> str:
    if not images or page < 1 or page > len(images):
        return _panel_empty_doc()

    image = images[page - 1]
    if image is None or getattr(image, "size", 1) == 0:
        return _panel_empty_doc()

    try:
        from PIL import Image, ImageDraw

        if image.ndim == 2:
            pil = Image.fromarray(image).convert("RGB")
        else:
            pil = Image.fromarray(image[:, :, ::-1])

        # Scale to display size
        max_h  = 1400
        scale  = 1.0
        if pil.height > max_h:
            scale = max_h / pil.height
            pil   = pil.resize((int(pil.width * scale), max_h), Image.Resampling.LANCZOS)

        if bbox is not None:
            x1 = max(0, int(bbox.x1 * scale) - 4)
            y1 = max(0, int(bbox.y1 * scale) - 6)
            x2 = min(pil.width,  int(bbox.x2 * scale) + 4)
            y2 = min(pil.height, int(bbox.y2 * scale) + 6)

            overlay = Image.new("RGBA", pil.size, (0, 0, 0, 0))
            draw    = ImageDraw.Draw(overlay)
            draw.rectangle([x1, y1, x2, y2],
                           fill=(255, 200, 50, 65),
                           outline=(217, 119, 6, 210),
                           width=2)
            pil = Image.alpha_composite(pil.convert("RGBA"), overlay).convert("RGB")

        buf  = io.BytesIO()
        pil.save(buf, format="PNG", optimize=True)
        data = base64.b64encode(buf.getvalue()).decode()
        return _doc_panel_html(data, page_num=page, total_pages=total_pages)

    except Exception as e:
        logger.debug("Highlight render failed: %s", e)
        return _panel_empty_doc()


def _crop_block_html(images: list, page: int, bbox) -> str:
    placeholder = "<div class='corr-crop-empty'>—</div>"
    if not images or page < 1 or page > len(images) or bbox is None:
        return placeholder
    image = images[page - 1]
    try:
        h, w = image.shape[:2]
        pw = max(12, int((bbox.x2 - bbox.x1) * 0.20))
        ph = max(12, int((bbox.y2 - bbox.y1) * 0.50))
        x1 = max(0, bbox.x1 - pw)
        y1 = max(0, bbox.y1 - ph)
        x2 = min(w, bbox.x2 + pw)
        y2 = min(h, bbox.y2 + ph)
        crop = image[y1:y2, x1:x2]
        if crop is None or crop.size == 0:
            return placeholder
        data = _ndarray_to_b64(crop, max_h=280)
        return f"<img src='data:image/png;base64,{data}' />"
    except Exception as e:
        logger.debug("Crop failed: %s", e)
        return placeholder


#  DOCUMENT / REVIEW HELPERS

def _btext(block) -> str:
    for attr in ("text", "content", "value"):
        v = getattr(block, attr, None)
        if v: return str(v)
    return ""


def _block_pages(doc) -> list[int]:
    pages: list[int] = []
    for b in getattr(doc, "blocks", []) or []:
        try:   pages.append(int(getattr(b, "page", 1) or 1))
        except Exception: pages.append(1)
    return sorted(set(pages or [1]))


def _build_dictionary(doc) -> list[str]:
    vocab: set[str] = set()
    for b in getattr(doc, "blocks", []) or []:
        for tok in _WORD_RE.findall(b.text or ""):
            norm = _normalize_word(tok)
            if len(norm) >= 3:
                vocab.add(norm)
    return sorted(vocab)


def _suggest_words(word: str, dictionary: list[str], top_k: int = 6) -> list[str]:
    norm = _normalize_word(word)
    if not norm or not dictionary:
        return []
    prefix = [w for w in dictionary if w.startswith(norm[:2])][:25]
    pool   = prefix if prefix else dictionary[:5000]
    out    = difflib.get_close_matches(norm, pool, n=top_k, cutoff=0.58)
    if norm not in out and norm in dictionary:
        out.insert(0, norm)
    seen: set[str] = set()
    result: list[str] = []
    for x in out:
        if x not in seen:
            result.append(x)
            seen.add(x)
    return result[:top_k]


def _collect_review_items(doc, dictionary: list[str]) -> list[dict]:
    items: list[dict] = []
    for block_idx, block in enumerate(getattr(doc, "blocks", []) or []):
        text = block.text or ""
        if not text.strip():
            continue
        for m in _WORD_RE.finditer(text):
            word = m.group()
            if not _looks_suspicious_word(word):
                continue
            items.append({
                "block_idx":   block_idx,
                "page":        int(getattr(block, "page", 1) or 1),
                "start":       m.start(),
                "end":         m.end(),
                "word":        word,
                "suggestions": _suggest_words(word, dictionary),
            })
    items.sort(key=lambda x: (x["page"], x["block_idx"], x["start"]))
    return items


def _render_ocr_html(
    doc,
    review_items: list[dict],
    active_idx:   int = -1,
    search_hi:    Optional[dict] = None,
) -> str:
    if doc is None:
        return _panel_empty_text()

    bmap: dict[int, list] = {}
    for ri, item in enumerate(review_items):
        bmap.setdefault(item["block_idx"], []).append(
            (item["start"], item["end"], ri)
        )

    blocks    = getattr(doc, "blocks", []) or []
    all_pages = sorted(set(int(getattr(b, "page", 1) or 1) for b in blocks))
    total_pg  = len(all_pages)

    parts: list[str] = []
    parts.append("<div class='panel-shell'>")

    n_susp = len(review_items)
    susp_label = (
        f"{n_susp} подозр. слов"  if n_susp else
        "Подозрительных слов нет"
    )
    susp_color = "color:var(--amber)" if n_susp else "color:var(--green)"
    parts.append(
        "<div class='panel-head'>"
        "<span class='panel-label'>Текст OCR</span>"
        f"<span class='panel-meta' style='{susp_color}'>{susp_label}</span>"
        "</div>"
    )

    parts.append("<div class='panel-body'>")
    parts.append("<div class='ocr-text-body'>")

    for page_num in all_pages:
        page_blocks = [
            (i, b) for i, b in enumerate(blocks)
            if int(getattr(b, "page", 1) or 1) == page_num
        ]
        pg_label = f"Страница {page_num}" + (f" / {total_pg}" if total_pg > 1 else "")
        parts.append(f"<div class='ocr-page-section'>")
        parts.append(f"<div class='ocr-page-label'>{pg_label}</div>")

        for block_idx, block in page_blocks:
            text = _btext(block).strip()
            if not text:
                continue

            if search_hi and id(block) in search_hi:
                parts.append(
                    f"<div class='ocr-text-block'>{search_hi[id(block)]}</div>"
                )
                continue

            suspicions = sorted(bmap.get(block_idx, []), key=lambda x: x[0])

            if not suspicions:
                parts.append(
                    f"<div class='ocr-text-block'>{html.escape(text)}</div>"
                )
                continue

            rendered = ""
            pos = 0
            for start, end, ri in suspicions:
                start = max(pos, start)
                if start >= end:
                    continue
                if start > pos:
                    rendered += html.escape(text[pos:start])
                word     = html.escape(text[start:end])
                act_cls  = " sw-active" if ri == active_idx else ""
                tip      = html.escape(text[start:end])
                rendered += (
                    f'<span class="sw{act_cls}" data-ri="{ri}" '
                    f'onclick="selectReviewItem({ri})" '
                    f'title="Нажмите для проверки: {tip}">'
                    f'{word}</span>'
                )
                pos = end

            if pos < len(text):
                rendered += html.escape(text[pos:])

            parts.append(f"<div class='ocr-text-block'>{rendered}</div>")

        parts.append("</div>")

    parts.append("</div>")
    parts.append("</div>")
    parts.append("</div>")

    if active_idx >= 0:
        parts.append(
            f"<script>setTimeout(function(){{"
            f"var el=document.querySelector('.sw.sw-active');"
            f"if(el)el.scrollIntoView({{behavior:'smooth',block:'center'}});"
            f"}},60);</script>"
        )

    return "".join(parts)


def _render_review_context(block_text: str, start: int, end: int) -> str:
    if not block_text:
        return "<div class='corr-ctx'>—</div>"
    window  = 130
    w_start = max(0, start - window)
    w_end   = min(len(block_text), end + window)
    prefix  = ("…" if w_start > 0 else "") + html.escape(block_text[w_start:start])
    mid     = f"<span class='hit'>{html.escape(block_text[start:end])}</span>"
    suffix  = html.escape(block_text[end:w_end]) + ("…" if w_end < len(block_text) else "")
    return f"<div class='corr-ctx'>{prefix}{mid}{suffix}</div>"



def _render_full_text_with_highlights(
    payload: dict,
    query: str,
    mode: str,
    engine_cls,
) -> str:
    """
    Render the full OCR text with all matches highlighted.
    Does not create new Gradio components; returns HTML for existing panels.
    """
    q = (query or "").strip()
    if not q or not payload:
        return ""

    doc = payload.get("doc")
    name = html.escape(str(payload.get("name") or ""))
    parts: list[str] = []
    match_count = 0
    first_mark = True

    def render_text_with_hits(raw: str, hits: list[tuple[int, int]]) -> str:
        nonlocal first_mark
        if not hits:
            return html.escape(raw)
        rendered = ""
        pos = 0
        for start, end in sorted(set(hits)):
            start = max(0, min(start, len(raw)))
            end = max(start, min(end, len(raw)))
            if start < pos:
                continue
            rendered += html.escape(raw[pos:start])
            word = html.escape(raw[start:end])
            if first_mark:
                rendered += f'<mark id="first-search-hit" class="first-hit">{word}</mark>'
                first_mark = False
            else:
                rendered += f"<mark>{word}</mark>"
            pos = end
        rendered += html.escape(raw[pos:])
        return rendered

    if doc is not None:
        blocks = getattr(doc, "blocks", []) or []
        try:
            engine = engine_cls(mode=mode)
            matches = engine.search(blocks, q)
        except Exception:
            matches = []

        hit_map: dict[int, list[tuple[int, int]]] = {}
        q_pat = re.compile(re.escape(q), re.IGNORECASE)
        for block in blocks:
            raw = (getattr(block, "text", "") or "").strip()
            if not raw:
                continue
            found = [(m.start(), m.end()) for m in q_pat.finditer(raw)]
            if found:
                hit_map[id(block)] = found

        match_count = sum(len(v) for v in hit_map.values())
        # If search engine found morph matches but exact regex did not, fall back to snippets.
        if match_count == 0 and matches:
            for m in matches:
                raw = (getattr(m.block, "text", "") or "").strip()
                snippet = m.highlighted_text()
                marked_words = re.findall(r"\[\[(.*?)\]\]", snippet or "")
                for marked in marked_words:
                    mm = re.search(re.escape(marked), raw, re.IGNORECASE)
                    if mm:
                        hit_map.setdefault(id(m.block), []).append((mm.start(), mm.end()))
            match_count = sum(len(v) for v in hit_map.values())

        all_pages = sorted(set(int(getattr(b, "page", 1) or 1) for b in blocks))
        total_pg = len(all_pages)
        for pg in all_pages:
            pg_blocks = [b for b in blocks if int(getattr(b, "page", 1) or 1) == pg]
            if total_pg > 1:
                parts.append(f"<span class='ocr-page-label'>Страница {pg} / {total_pg}</span>")
            for block in pg_blocks:
                raw = (getattr(block, "text", "") or "").strip()
                if not raw:
                    continue
                rendered = render_text_with_hits(raw, hit_map.get(id(block), []))
                parts.append(f"<div class='ocr-text-block'>{rendered}</div>")
    else:
        raw = str(payload.get("text") or "")
        if not raw.strip():
            return ""
        q_pat = re.compile(re.escape(q), re.IGNORECASE)
        hits = [(m.start(), m.end()) for m in q_pat.finditer(raw)]
        match_count = len(hits)
        parts.append(f"<div class='ocr-text-block'>{render_text_with_hits(raw, hits)}</div>")

    if not parts:
        return ""

    badge_count = (
        f'<span class="search-hit-badge">{match_count}</span> совпадений'
        if match_count else "Совпадений не найдено"
    )
    scroll_js = (
        "<script>setTimeout(function(){"
        "var el=document.getElementById('first-search-hit');"
        "if(el){el.scrollIntoView({behavior:'smooth',block:'center'});}"
        "},120);</script>"
    )

    return (
        "<div class='panel-shell'>"
        "<div class='search-hit-banner'>"
        f"<strong>{name}</strong>&ensp;·&ensp;{badge_count}"
        f"&ensp;·&ensp;<em style='color:var(--ink-4);font-size:11px'>запрос: «{html.escape(q)}»</em>"
        "</div>"
        "<div class='panel-body'>"
        "<div class='search-full-view'>"
        + "".join(parts) +
        "</div></div>" + scroll_js + "</div>"
    )

#  BUILD INTERFACE

def _build_interface():
    import gradio as gr
    from config import OCRConfig
    from domain.schemas import OCRBlock, OCRDocument
    from pipeline.orchestration import attach_metadata, make_pipeline
    from postprocess.formatter import OCRFormatter
    from search.engine import OCRSearchEngine

    _file_s: dict = {"doc": None, "text": "", "file_path": None, "images": [], "payload": None}
    _folder_s: dict = {
        "doc": None,
        "text": "",
        "file_path": None,
        "images": [],
        "folder_index": {},
        "index_order": [],
        "global_index": {},
        "global_order": [],
        "current_folder": None,
    }

    from typing import Any
    _pipeline_cache: dict[tuple, Any] = {}

    _live_progress = {
        "file":   {"text": "", "percent": 0.0, "active": False},
        "folder": {"text": "", "percent": 0.0, "active": False},
    }

    def _make_ui_progress_sink(kind: str):
        terminal_sink = TerminalProgressPrinter()
        if kind not in {"file", "folder"}:
            raise ValueError(f"Unsupported progress kind: {kind!r}")

        def callback(event):
            terminal_sink(event)
            parts = []
            if event.file_path:
                parts.append(f"Файл: {Path(event.file_path).name}")
            if event.page_count > 0:
                parts.append(f"Страница: {event.page}/{event.page_count}")
            elif event.page > 0:
                parts.append(f"Страница: {event.page}")
            if event.route:
                parts.append(f"Route: {event.route}")
            if event.engine:
                parts.append(f"Engine: {event.engine}")
            if event.stage:
                parts.append(f"Stage: {event.stage}")
            if event.message:
                parts.append(event.message)
            if event.percent > 0:
                parts.append(f"Прогресс: {event.percent:.1f}%")
            _live_progress[kind]["text"]    = " | ".join(parts)
            _live_progress[kind]["percent"] = float(event.percent or 0.0)
            _live_progress[kind]["active"]  = True

        return callback

    def _reset_file_progress():
        _live_progress["file"] = {"text": "", "percent": 0.0, "active": False}

    def _reset_folder_progress():
        _live_progress["folder"] = {"text": "", "percent": 0.0, "active": False}

    def _poll_file_progress():
        state   = _live_progress["file"]
        text    = state.get("text", "") or ""
        percent = float(state.get("percent", 0.0) or 0.0)
        active  = bool(state.get("active", False))
        return (
            _su(text, vis=active and bool(text)),
            gr.update(value=percent, visible=active),
        )

    def _poll_folder_progress():
        state   = _live_progress["folder"]
        text    = state.get("text", "") or ""
        percent = float(state.get("percent", 0.0) or 0.0)
        active  = bool(state.get("active", False))
        return (
            _su(text, vis=active and bool(text)),
            gr.update(value=percent, visible=active),
        )

    def _rp(f) -> Optional[str]:
        if f is None:
            return None
        if isinstance(f, (str, Path)):
            return str(f)
        if hasattr(f, "name"):
            return str(f.name)
        return str(f)

    def _make_pipeline(use_gpu, pc, hw, trocr, tess, surya_enabled, dbg, progress_callback=None):
        key = (
            bool(use_gpu), bool(pc), bool(hw),
            (trocr or "").strip() or None,
            bool(tess), bool(surya_enabled), bool(dbg),
        )
        if key in _pipeline_cache:
            pipe = _pipeline_cache[key]
            try:
                pipe.progress_callback = progress_callback
            except Exception:
                pass
            return pipe
        cfg = OCRConfig(
            use_gpu=use_gpu,
            enable_postcorrect=pc,
            enable_handwriting_ocr=hw,
            trocr_model_id=(trocr or "").strip() or None,
            enable_tesseract_ocr=tess,
            enable_surya_ocr=surya_enabled,
            debug=dbg,
        )
        pipe = make_pipeline(cfg, progress_callback=progress_callback)
        _pipeline_cache[key] = pipe
        return pipe

    def _load_images(source_path: str) -> list:
        images: list = []
        try:
            path = Path(source_path).expanduser().resolve()
            ext = path.suffix.lower()
            if ext in {".tif", ".tiff"}:
                from doc_io.loaders.tiff_loader import TiffLoader
                images = TiffLoader().load_all_frames(str(path))
            elif ext in {".png", ".jpg", ".jpeg", ".bmp", ".webp"}:
                from doc_io.loaders.image_loader import ImageLoader
                images = [ImageLoader().load(str(path))]
            elif ext == ".pdf":
                from doc_io.extractors.pdf_extractor import PDFExtractor
                images = PDFExtractor(OCRConfig()).render_pages(str(path))
        except Exception as e:
            logger.warning("Could not load source images: %s", e)
        return images

    def _iter_supported_files(folder_path: str) -> list[Path]:
        root = Path(folder_path).expanduser().resolve()
        files = [
            p for p in root.rglob("*")
            if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS and p.name != '.ocr_index.json'
        ]
        files.sort(key=lambda x: str(x).lower())
        return files

    def _index_file_path(folder_path: str | Path) -> Path:
        return Path(folder_path).expanduser().resolve() / '.ocr_index.json'

    def _normalize_source_type(v: str) -> Literal["pdf", "tiff", "image", "text"]:
        v = (v or '').lower().strip()
        if v in {'tif', 'tiff'}:  return 'tiff'
        if v == 'pdf':             return 'pdf'
        if v == 'image':           return 'image'
        if v == 'text':            return 'text'
        return 'image'

    def _normalize_processing_mode(v: str) -> Literal["direct_text", "printed_ocr", "handwritten_ocr", "mixed_ocr"]:
        v = (v or '').lower().strip()
        if v == 'direct_text':      return 'direct_text'
        if v == 'printed_ocr':      return 'printed_ocr'
        if v == 'handwritten_ocr':  return 'handwritten_ocr'
        if v == 'mixed_ocr':        return 'mixed_ocr'
        return 'printed_ocr'

    def _make_payload_from_saved_item(item) -> Optional[dict]:
        if not isinstance(item, dict):
            return None
        path_str = str(item.get('path') or item.get('source_path') or '').strip()
        if not path_str:
            return None
        path = Path(path_str)
        try:
            path = path.expanduser().resolve()
        except Exception:
            pass
        raw_json = item.get('ocr_json', item)
        parsed = None
        if raw_json:
            try:
                parsed = json.loads(raw_json) if isinstance(raw_json, str) else raw_json
            except Exception:
                parsed = None
        doc = None
        if isinstance(parsed, dict) and parsed.get('blocks'):
            try:
                blocks = []
                for i, b in enumerate(parsed.get('blocks') or []):
                    if not isinstance(b, dict):
                        continue
                    blocks.append(OCRBlock(
                        text=str(b.get('text') or ''),
                        confidence=float(b.get('confidence', 0.0) or 0.0),
                        page=int(b.get('page', 1) or 1),
                        reading_order=int(b.get('reading_order', i) or i),
                        is_handwritten=bool(b.get('is_handwritten', False)),
                    ))
                doc = OCRDocument(
                    source_path=str(path),
                    source_type=_normalize_source_type(str(parsed.get('source_type') or item.get('source_type') or 'image')),
                    processing_mode=_normalize_processing_mode(str(parsed.get('processing_mode') or item.get('processing_mode') or 'printed_ocr')),
                    blocks=blocks,
                    page_count=int(parsed.get('page_count', item.get('page_count', 1)) or 1),
                    rescue_used=bool(parsed.get('rescue_used', False)),
                )
                try:
                    doc = attach_metadata(doc, path, path.parent)
                except Exception:
                    pass
            except Exception:
                doc = None
        fallback_text = str(item.get('ocr_text') or '')
        if not fallback_text and isinstance(parsed, dict):
            fallback_text = '\n'.join(
                str(b.get('text') or '') for b in (parsed.get('blocks') or [])
                if isinstance(b, dict) and str(b.get('text') or '').strip()
            )
        fallback_json = raw_json if isinstance(raw_json, str) else json.dumps(raw_json or {}, ensure_ascii=False, indent=2)
        pages    = int(item.get('page_count', parsed.get('page_count', 1) if isinstance(parsed, dict) else 1) or 1)
        blocks_n = int(item.get('block_count', len(parsed.get('blocks') or []) if isinstance(parsed, dict) else 0) or 0)
        mode     = str(item.get('processing_mode') or (parsed.get('processing_mode') if isinstance(parsed, dict) else '') or 'printed_ocr')
        return {
            'path': str(path), 'name': str(item.get('name') or item.get('title') or path.name),
            'doc': doc, 'text': fallback_text, 'json': fallback_json, 'images': [],
            'pages': pages, 'blocks': blocks_n, 'mode': mode,
        }

    def _load_saved_folder_index(folder_path: str, fmt: str):
        raw = json.loads(_index_file_path(folder_path).read_text(encoding='utf-8'))
        if isinstance(raw, list):
            docs = raw
        elif isinstance(raw, dict):
            docs = raw.get('documents') or []
        else:
            docs = []
        indexed, order = {}, []
        for item in docs:
            payload = _make_payload_from_saved_item(item)
            if not payload:
                continue
            indexed[payload['path']] = payload
            order.append(payload['path'])
        if fmt == 'JSON':
            for fp in order:
                if indexed[fp].get('json'):
                    indexed[fp]['text'] = indexed[fp]['json']
        return indexed, order

    def _check_saved_index(folder_path: str):
        fp = (folder_path or '').strip()
        if not fp:
            return _su('', False), gr.update(visible=False)
        try:
            idx = _index_file_path(fp)
        except Exception:
            return _su('', False), gr.update(visible=False)
        if idx.exists():
            return _su(f'✓ Найден сохраненный индекс: {idx.name}'), gr.update(visible=True)
        return _su('Сохраненный индекс не найден.'), gr.update(visible=False)
        
    def _load_saved_index_entry(folder_path: str | Path, file_path: Path, fmt: str):
        try:
            idx = _index_file_path(folder_path)
            if not idx.exists():
                return None

            data = json.loads(idx.read_text(encoding="utf-8"))
            documents = data.get("documents", [])

            file_abs = str(file_path.expanduser().resolve())
            file_name = file_path.name

            for item in documents:
                saved_path = str(Path(item.get("path", "")).expanduser().resolve())
                saved_name = item.get("name", "")

                if saved_path != file_abs and saved_name != file_name:
                    continue

                ocr_json = item.get("ocr_json", "")
                ocr_text = item.get("ocr_text", "")

                if not ocr_json:
                    return None

                from domain.schemas import OCRDocument

                doc_data = json.loads(ocr_json)
                doc = OCRDocument.model_validate(doc_data)

                return {
                    "path": item.get("path", file_abs),
                    "name": item.get("name", file_name),
                    "doc": doc,
                    "text": ocr_text,
                    "json": ocr_json,
                    "images": _load_images(str(file_path)),
                    "pages": item.get("page_count", getattr(doc, "page_count", 1)),
                    "blocks": item.get("block_count", len(getattr(doc, "blocks", []) or [])),
                    "mode": item.get("processing_mode", getattr(doc, "processing_mode", "")),
                }

            return None

        except Exception:
            logger.exception("Failed to load saved OCR index entry for %s", file_path)
            return None

    def _doc_text(doc, fmt):
        return OCRFormatter.to_json(doc) if fmt == 'JSON' else OCRFormatter.to_display_text(doc)

    def _doc_to_payload(doc, path: Path, fmt: str, images=None):
        return {
            'path': str(path), 'name': path.name, 'doc': doc,
            'text': _doc_text(doc, fmt), 'json': OCRFormatter.to_json(doc),
            'images': images or [],
            'pages': getattr(doc, 'page_count', 1),
            'blocks': len(getattr(doc, 'blocks', []) or []),
            'mode': getattr(doc, 'processing_mode', ''),
        }

    def _render_stats(payload, indexed_count=0):
        if not payload:
            return ''
        extra = f' · indexed: {indexed_count}' if indexed_count else ''
        return f"✓ Страниц: {payload['pages']} · Блоков: {payload['blocks']} · {payload['mode'] or 'ocr'}{extra}"

    def _doc_html_for_payload(payload):
        if not payload:
            return _panel_empty_doc()
        b64 = None
        if payload.get('images'):
            try:
                b64 = _ndarray_to_b64(payload['images'][0])
            except Exception:
                b64 = None
        if not b64:
            b64 = _page_to_b64_from_file(payload['path'], 1)
        return _doc_panel_html(
            b64, label='Оригинал', sublabel=payload['name'],
            page_num=1, total_pages=max(1, payload.get('pages', 1)),
        )

    def _file_run_outputs_blank(msg=''):
        return (
            gr.update(value='', visible=True),
            _hu(_panel_empty_doc()),
            _su(msg, bool(msg)),
            _fu(),
            _su('', False),
            gr.update(visible=False, value=''),
            gr.update(visible=False),
            gr.update(visible=False),
            _hu('', False),
            _su('', False),
            gr.update(visible=False),
        )

    def _render_single_file_search_html(query: str, mode: str) -> tuple[str, str]:
        payload = _file_s.get('payload')
        if not payload:
            return '', ''
        q = (query or '').strip()
        if not q:
            return '', ''

        highlighted = _render_full_text_with_highlights(
            payload, q, mode=mode, engine_cls=OCRSearchEngine
        )
        if not highlighted:
            return '', f'Совпадений по «{q}» не найдено.'

        doc = payload.get('doc')
        if doc is not None:
            try:
                engine = OCRSearchEngine(mode=mode)
                n = len(engine.search(getattr(doc, 'blocks', []) or [], q))
            except Exception:
                n = 0
        else:
            n = len(re.findall(re.escape(q), payload.get('text') or '', re.IGNORECASE))

        return highlighted, f'✓ Найдено совпадений: {n}'

    def run_single_file(file_obj, use_gpu, pc, hw, trocr, tess, surya_enabled, dbg, fmt):
        fp = _rp(file_obj)
        if not fp:
            yield _file_run_outputs_blank('⚠ Загрузите файл.')
            return

        path = Path(fp).expanduser().resolve()
        _reset_file_progress()
        _live_progress["file"]["active"]  = True
        _live_progress["file"]["text"]    = f"Файл: {path.name} | Stage: queued"
        _live_progress["file"]["percent"] = 0.0

        yield (
            gr.update(value='', visible=True),
            _hu(_panel_empty_doc()),
            _su(f'⏳ Обработка файла: {path.name}'),
            _fu(),
            _su(''),
            gr.update(visible=False, value=''),
            gr.update(visible=False),
            gr.update(visible=False),
            _hu('', False),
            _su('', False),
            gr.update(visible=True),
        )

        try:
            progress_cb = _make_ui_progress_sink("file")
            pipe = _make_pipeline(use_gpu, pc, hw, trocr, tess, surya_enabled, dbg, progress_callback=progress_cb)
            doc  = pipe.run(str(path))
            doc  = attach_metadata(doc, path, root=path.parent)
            payload = _doc_to_payload(doc, path, fmt, images=_load_images(str(path)))
        except Exception as e:
            logger.exception('OCR failed')
            _live_progress["file"]["active"] = False
            yield _file_run_outputs_blank(f'✗ Ошибка OCR: {e}')
            return

        _file_s.update(
            doc=payload['doc'], text=payload['json'] if fmt == 'JSON' else payload['text'],
            file_path=payload['path'], images=payload['images'], payload=payload,
        )

        _live_progress["file"]["percent"] = 100.0
        _live_progress["file"]["active"]  = False

        final_status = _render_stats(payload)
        live_text = _live_progress["file"]["text"]
        if live_text:
            final_status = final_status + "\n\n" + live_text

        yield (
            gr.update(value=_file_s['text']),
            _hu(_doc_html_for_payload(payload)),
            _su(final_status),
            _fu(),
            _su(''),
            gr.update(visible=True, value=''),
            gr.update(visible=True),
            gr.update(visible=True),
            _hu('', False),
            _su('', False),
            gr.update(visible=False),
        )

    def save_single_file(current_text, fmt):
        text = current_text or _file_s.get('text') or ''
        if not text.strip():
            return _su('⚠ Нечего сохранять.'), _fu()
        payload = _file_s.get('payload')
        if payload:
            if fmt == 'JSON': payload['json'] = text
            else:             payload['text'] = text
            _file_s['text'] = text
        suffix = '.json' if fmt == 'JSON' else '.txt'
        tmp = tempfile.NamedTemporaryFile(mode='w', suffix=suffix, delete=False, encoding='utf-8')
        tmp.write(text)
        tmp.close()
        return _su('✓ Изменения сохранены в файл для скачивания.'), _fu(tmp.name)

    def download_single_json(current_text):
        text = current_text or _file_s.get('text') or ''
        if not text.strip():
            return _fu()
        payload = _file_s.get('payload')
        if payload and payload.get('json'):
            data = payload['json']
        else:
            data = json.dumps({'text': text}, ensure_ascii=False, indent=2)
        tmp = tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False, encoding='utf-8')
        tmp.write(data)
        tmp.close()
        return _fu(tmp.name)

    def search_single_file(query, mode):
        if not _file_s.get('payload'):
            return _hu('', False), _su('⚠ Сначала выполните OCR.')
        html_out, msg = _render_single_file_search_html(query, mode)
        return _hu(html_out, bool(html_out)), _su(msg)

    def reset_single_file(*_args):
        _file_s.update(doc=None, text='', file_path=None, images=[], payload=None)
        return _file_run_outputs_blank('')

    # Folder helpers

    def _folder_doc_choices(selected=None):
        choices = []
        base = Path(_folder_s['current_folder']).resolve() if _folder_s.get('current_folder') else None
        for fp in _folder_s['global_order']:
            try:
                label = str(Path(fp).resolve().relative_to(base)) if base else Path(fp).name
            except Exception:
                label = Path(fp).name
            choices.append((label, fp))
        value = selected if selected in _folder_s['global_index'] else (choices[0][1] if choices else None)
        return gr.update(choices=choices, value=value, visible=bool(choices))

    def _folder_search_choices(results):
        if not results:
            return gr.update(choices=[], value=None, visible=False)
        choices = [
            (
                f"[{r['count']}] {Path(r['path']).name}  —  {r['summary'][:80]}{'…' if len(r['summary'])>80 else ''}",
                r['path'],
            )
            for r in results
        ]
        return gr.update(choices=choices, value=choices[0][1], visible=True)

    def _folder_blank(msg=''):
        return (
            gr.update(value='', visible=True),
            _hu(_panel_empty_doc()),
            _su(msg),
            _folder_doc_choices(None),
            _folder_search_choices([]),
            _fu(),
            gr.update(visible=False, value=''),
            gr.update(visible=False),
            gr.update(visible=False),
            _su(''),
            *_check_saved_index(_folder_s.get('current_folder') or ''),
            gr.update(visible=False),
            gr.update(visible=False),
            gr.update(value='', visible=False),
        )

    # open_folder_doc opens selected document only. Search/highlighting is disabled.

    def open_folder_doc(selected_path, fmt, last_query=""):
        payload = _folder_s['global_index'].get(selected_path)
        if not payload:
            return (
                _hu(_panel_empty_doc()),
                gr.update(value='', visible=True),
                _su(''),
                gr.update(value=None, visible=False),
                gr.update(value='', visible=False),
            )
        _folder_s.update(
            doc=payload['doc'],
            text=payload['json'] if fmt == 'JSON' else payload['text'],
            file_path=payload['path'],
            images=payload['images'],
        )
        doc_html  = _doc_html_for_payload(payload)
        stats     = _render_stats(payload, indexed_count=len(_folder_s['index_order']))
        plain_txt = payload['json'] if fmt == 'JSON' else (payload.get('text') or '')

        return (
            _hu(doc_html),
            gr.update(value=plain_txt, visible=True),
            _su(stats),
            gr.update(value=None, visible=False),
            gr.update(value='', visible=False),
        )

    def search_folder(query, mode):
        """
        Search across indexed folder documents.
        Returns only the selectable results list + status + saved query.
        It does NOT auto-open the first result, so the user can choose a file
        from the results list and the preview/text panels are not overwritten.
        """
        q = (query or '').strip()
        if not q:
            return (
                _folder_search_choices([]),
                _su(''),
                q,
            )

        engine = OCRSearchEngine(mode=mode)
        q_cmp  = q.lower()
        results = []

        for fp in _folder_s['global_order']:
            payload = _folder_s['global_index'].get(fp)
            if not payload:
                continue

            doc = payload.get('doc')
            if doc is not None:
                matches = engine.search(getattr(doc, 'blocks', []) or [], q)
                if not matches:
                    continue
                first       = matches[0]
                snippet_raw = first.highlighted_text()
                summary     = re.sub(r'\[\[(.*?)\]\]', r'\1', snippet_raw)
                summary     = re.sub(r'\s+', ' ', summary).strip()
                count       = len(matches)
            else:
                text  = re.sub(r'\s+', ' ', str(payload.get('text') or '')).strip()
                low   = text.lower()
                pos   = low.find(q_cmp)
                if pos < 0:
                    continue
                start   = max(0, pos - 60)
                end     = min(len(text), pos + len(q) + 80)
                summary = text[start:end].strip()
                if start > 0:
                    summary = '…' + summary
                if end < len(text):
                    summary += '…'
                count = low.count(q_cmp) or 1

            results.append({
                'path': fp,
                'count': count,
                'summary': summary[:140],
            })

        if not results:
            return (
                _folder_search_choices([]),
                _su(f'Совпадений по «{q}» не найдено.'),
                q,
            )

        results.sort(key=lambda r: -r['count'])

        return (
            _folder_search_choices(results),
            _su(f'✓ Найдено файлов: {len(results)}. Выберите файл в списке результатов ниже.'),
            q,
        )

    def run_folder(folder_path, use_gpu, pc, hw, trocr, tess, surya_enabled, dbg, fmt):
        folder_str = (folder_path or '').strip()
        if not folder_str:
            yield _folder_blank('⚠ Укажите путь к папке.')
            return

        try:
            files = _iter_supported_files(folder_str)
        except Exception as e:
            yield _folder_blank(f'✗ Ошибка доступа к папке: {e}')
            return

        if not files:
            _folder_s['current_folder'] = str(Path(folder_str).expanduser().resolve())
            yield _folder_blank('⚠ В папке не найдено поддерживаемых файлов.')
            return

        _reset_folder_progress()
        _live_progress["folder"]["active"]  = True
        _live_progress["folder"]["text"]    = "Stage: queued"
        _live_progress["folder"]["percent"] = 0.0

        progress_cb = _make_ui_progress_sink("folder")
        pipe = _make_pipeline(use_gpu, pc, hw, trocr, tess, surya_enabled, dbg, progress_callback=progress_cb)

        indexed, order = {}, []
        total = len(files)

        for i, path in enumerate(files, start=1):
            _folder_s['current_folder'] = str(Path(folder_str).expanduser().resolve())
            overall_percent = ((i - 1) / max(total, 1)) * 100.0
            _live_progress["folder"]["percent"] = overall_percent
            _live_progress["folder"]["text"]    = f"Файл {i}/{total}: {path.name}"

            yield (
                gr.update(value='', visible=True),
                _hu(_panel_empty_doc()),
                _su(f'⏳ Индексация {i}/{total}: {path.name}'),
                _folder_doc_choices(None),
                _folder_search_choices([]),
                _fu(),
                gr.update(visible=False, value=''),
                gr.update(visible=False),
                gr.update(visible=False),
                _su(''),
                *_check_saved_index(folder_str),
                gr.update(visible=False),
                gr.update(visible=True),
                gr.update(value='', visible=False),
            )

            try:
                root = Path(folder_str).expanduser().resolve()

                cached_payload = _load_saved_index_entry(root, path, fmt)

                if cached_payload is not None:
                    payload = cached_payload
                    logger.info("Loaded OCR from saved index: %s", path)
                else:
                    doc = pipe.run(str(path))
                    doc = attach_metadata(doc, path, root=root)
                    payload = _doc_to_payload(doc, path, fmt, images=_load_images(str(path)))

                indexed[payload["path"]] = payload
                order.append(payload["path"])

            except Exception:
                logger.exception("Folder OCR failed for %s", path)
                continue

        if not indexed:
            _live_progress["folder"]["active"] = False
            yield _folder_blank('✗ Не удалось проиндексировать ни один файл из папки.')
            return

        _folder_s['folder_index']   = indexed
        _folder_s['index_order']    = order
        _folder_s['current_folder'] = str(Path(folder_str).expanduser().resolve())

        for fp in order:
            _folder_s['global_index'][fp] = indexed[fp]
            if fp not in _folder_s['global_order']:
                _folder_s['global_order'].append(fp)

        # auto-save index
        try:
            idx   = _index_file_path(_folder_s['current_folder'])
            items = []
            for doc_fp in order:
                entry = indexed.get(doc_fp)
                if not entry:
                    continue
                items.append({
                    'path': entry['path'], 'name': entry['name'],
                    'page_count': entry['pages'], 'block_count': entry['blocks'],
                    'processing_mode': entry['mode'],
                    'ocr_json': entry['json'], 'ocr_text': entry['text'],
                })
            idx.write_text(
                json.dumps({'folder': _folder_s['current_folder'], 'documents': items}, ensure_ascii=False, indent=2),
                encoding='utf-8',
            )
        except Exception:
            logger.exception('Auto-save folder index failed')

        current = indexed[order[0]]
        _folder_s.update(
            doc=current['doc'],
            text=current['json'] if fmt == 'JSON' else current['text'],
            file_path=current['path'],
            images=current['images'],
        )

        _live_progress["folder"]["percent"] = 100.0
        _live_progress["folder"]["active"]  = False

        final_status = _render_stats(current, indexed_count=len(order))
        live_text = _live_progress["folder"]["text"]
        if live_text:
            final_status = final_status + "\n\n" + live_text

        yield (
            gr.update(value=_folder_s['text']),
            _hu(_doc_html_for_payload(current)),
            _su(final_status),
            _folder_doc_choices(current['path']),
            _folder_search_choices([]),
            _fu(),
            gr.update(visible=False, value=''),
            gr.update(visible=False),
            gr.update(visible=False),
            _su(''),
            *_check_saved_index(folder_str),
            gr.update(visible=True),
            gr.update(visible=False),
            gr.update(value='', visible=False),
        )

    def load_saved_index(folder_path, fmt):
        fp = (folder_path or '').strip()
        if not fp:
            return _folder_blank('⚠ Укажите путь к папке.')
        try:
            indexed, order = _load_saved_folder_index(fp, fmt)
        except Exception as e:
            logger.exception('Load saved index failed')
            return (
                gr.update(value='', visible=True), _hu(_panel_empty_doc()), _su(f'✗ Не удалось загрузить индекс: {e}'),
                _folder_doc_choices(None), _folder_search_choices([]), _fu(),
                gr.update(visible=False, value=''), gr.update(visible=False), gr.update(visible=False),
                _su(''), *_check_saved_index(fp), gr.update(visible=False), gr.update(visible=False),
                gr.update(value='', visible=False),
            )
        if not indexed:
            return (
                gr.update(value='', visible=True), _hu(_panel_empty_doc()), _su('⚠ Сохраненный индекс пустой или поврежден.'),
                _folder_doc_choices(None), _folder_search_choices([]), _fu(),
                gr.update(visible=False, value=''), gr.update(visible=False), gr.update(visible=False),
                _su(''), *_check_saved_index(fp), gr.update(visible=False), gr.update(visible=False),
                gr.update(value='', visible=False),
            )
        _folder_s['folder_index']   = indexed
        _folder_s['index_order']    = order
        _folder_s['current_folder'] = str(Path(fp).expanduser().resolve())
        for doc_fp in order:
            _folder_s['global_index'][doc_fp] = indexed[doc_fp]
            if doc_fp not in _folder_s['global_order']:
                _folder_s['global_order'].append(doc_fp)
        current = indexed[order[0]]
        _folder_s.update(
            doc=current['doc'],
            text=current['json'] if fmt == 'JSON' else current['text'],
            file_path=current['path'],
            images=current['images'],
        )
        return (
            gr.update(value=_folder_s['text']),
            _hu(_doc_html_for_payload(current)),
            _su(_render_stats(current, indexed_count=len(order))),
            _folder_doc_choices(current['path']),
            _folder_search_choices([]),
            _fu(),
            gr.update(visible=False, value=''),
            gr.update(visible=False),
            gr.update(visible=False),
            _su(f'✓ Загружен сохраненный индекс: {len(order)} документ(ов).'),
            *_check_saved_index(fp),
            gr.update(visible=True),
            gr.update(visible=False),
            gr.update(value='', visible=False),
        )

    def sync_folder_text(text_value, fmt):
        current_text = text_value or ''
        _folder_s['text'] = current_text
        fp      = _folder_s.get('file_path')
        payload = _folder_s['global_index'].get(fp) if fp else None
        if payload:
            if fmt == 'JSON': payload['json'] = current_text
            else:             payload['text'] = current_text
            if fp in _folder_s['folder_index']:
                _folder_s['folder_index'][fp] = payload
            _folder_s['global_index'][fp] = payload
        return gr.update()

    def save_folder(current_text, fmt):
        text = current_text or _folder_s.get('text') or ''
        if not text.strip():
            return _su('⚠ Нечего сохранять.'), _fu()
        fp      = _folder_s.get('file_path')
        payload = _folder_s['global_index'].get(fp) if fp else None
        if payload:
            if fmt == 'JSON': payload['json'] = text
            else:             payload['text'] = text
            if fp in _folder_s['folder_index']:
                _folder_s['folder_index'][fp] = payload
        if _folder_s.get('current_folder') and _folder_s['folder_index']:
            idx   = _index_file_path(_folder_s['current_folder'])
            items = []
            for doc_fp in _folder_s['index_order']:
                entry = _folder_s['folder_index'].get(doc_fp)
                if not entry: continue
                items.append({'path': entry['path'], 'name': entry['name'], 'page_count': entry['pages'],
                              'block_count': entry['blocks'], 'processing_mode': entry['mode'],
                              'ocr_json': entry['json'], 'ocr_text': entry['text']})
            idx.write_text(json.dumps({'folder': _folder_s.get('current_folder'), 'documents': items}, ensure_ascii=False, indent=2), encoding='utf-8')
            return _su(f'✓ Индекс сохранен: {idx.name}'), _fu(str(idx))
        tmp   = tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False, encoding='utf-8')
        items = []
        for doc_fp in _folder_s['index_order']:
            entry = _folder_s['folder_index'].get(doc_fp)
            if not entry: continue
            items.append({'path': entry['path'], 'name': entry['name'], 'page_count': entry['pages'],
                          'block_count': entry['blocks'], 'processing_mode': entry['mode'],
                          'ocr_json': entry['json'], 'ocr_text': entry['text']})
        if not items and payload:
            items.append({'path': payload['path'], 'name': payload['name'], 'page_count': payload['pages'],
                          'block_count': payload['blocks'], 'processing_mode': payload['mode'],
                          'ocr_json': payload['json'], 'ocr_text': payload['text']})
        tmp.write(json.dumps({'folder': _folder_s.get('current_folder'), 'documents': items}, ensure_ascii=False, indent=2))
        tmp.close()
        return _su('✓ Активной папки нет – сохранен JSON для скачивания.'), _fu(tmp.name)

    def download_folder_json(current_text):
        tmp   = tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False, encoding='utf-8')
        items = []
        for doc_fp in _folder_s['index_order']:
            entry = _folder_s['folder_index'].get(doc_fp)
            if not entry: continue
            items.append({'path': entry['path'], 'name': entry['name'], 'page_count': entry['pages'],
                          'block_count': entry['blocks'], 'processing_mode': entry['mode'],
                          'ocr_json': entry['json'], 'ocr_text': entry['text']})
        tmp.write(json.dumps({'folder': _folder_s.get('current_folder'), 'documents': items}, ensure_ascii=False, indent=2))
        tmp.close()
        return _fu(tmp.name)

    def reset_folder(*_args):
        _folder_s.update(doc=None, text='', file_path=None, images=[], folder_index={}, index_order=[], current_folder=None)
        return _folder_blank('')

    # UI layout

    with gr.Blocks(title='OCR Review', css=APP_CSS) as demo:
        with gr.Column(elem_id='ocr-shell'):
            with gr.Column(elem_classes='hero-wrap'):
                gr.HTML('<h1>OCR Review</h1>')
                gr.HTML('<p class="hero-sub">Tesseract-first OCR с Surya для сложных страниц</p>')

                with gr.Accordion('⚙ Настройки движка', open=False):
                    with gr.Row():
                        use_gpu      = gr.Checkbox(label='GPU',              value=False, scale=1)
                        enable_pc    = gr.Checkbox(label='Пост-коррекция',   value=True,  scale=2)
                        enable_tess  = gr.Checkbox(label='Tesseract OCR',    value=True,  scale=2)
                        enable_surya = gr.Checkbox(label='Surya OCR',        value=True,  scale=2)
                        debug_mode   = gr.Checkbox(label='Debug',            value=False, scale=1)
                    with gr.Row():
                        enable_hw = gr.Checkbox(label='Handwriting OCR (legacy)', value=False, scale=2)
                    trocr_model = gr.Textbox(
                        label='TrOCR model (HuggingFace ID)',
                        value='DGurgurov/cyrillic_trocr',
                        placeholder='microsoft/trocr-large-handwritten',
                    )

                engine_inputs = [use_gpu, enable_pc, enable_hw, trocr_model, enable_tess, enable_surya, debug_mode]

            gr.HTML('<div class="divider"></div>')

            with gr.Tabs():

                # Tab: single file
                with gr.Tab('Один файл'):
                    with gr.Row(elem_classes='upload-toolbar'):
                        file_input = gr.File(
                            label='Файл',
                            file_types=['.pdf','.png','.jpg','.jpeg','.tif','.tiff','.bmp','.webp','.txt'],
                            scale=5,
                        )
                        with gr.Column(scale=2, min_width=180):
                            file_fmt = gr.Radio(['Plain text', 'JSON'], value='Plain text', label='Формат')
                            with gr.Row():
                                file_run_btn  = gr.Button('▶ Запустить OCR', variant='primary', scale=3)
                                file_stop_btn = gr.Button('⏹ Стоп', variant='stop', scale=1, visible=False)

                    file_stats       = gr.Markdown('', elem_classes='status-md', visible=False)
                    file_live_status = gr.Markdown('', elem_classes='status-md', visible=False)
                    file_progress    = gr.Slider(label='Прогресс OCR', minimum=0, maximum=100, value=0, step=0.1, interactive=False, visible=False)

                    with gr.Row(elem_classes='upload-toolbar'):
                        file_search_q    = gr.Textbox(label='', placeholder='Поиск по текущему документу…', scale=4, visible=False)
                        file_search_mode = gr.Radio(['morph', 'exact'], value='morph', label='', scale=2, visible=False)
                        file_search_btn  = gr.Button('Найти', scale=1, visible=False)
                    file_search_preview = gr.HTML('', visible=False)
                    file_search_status  = gr.Markdown('', elem_classes='status-md', visible=False)
                    file_export         = gr.File(label='Файл', visible=False)
                    file_action         = gr.Markdown('', elem_classes='status-md', visible=False)

                    with gr.Row(elem_classes='main-panels'):
                        with gr.Column(scale=10, min_width=300, elem_classes='panel-doc'):
                            file_doc_panel = gr.HTML(_panel_empty_doc())
                        with gr.Column(scale=12, min_width=300, elem_classes='panel-text'):
                            file_text = gr.Textbox(
                                label='Текст OCR', elem_id='ocr-text-editor',
                                value='', lines=28, max_lines=36, interactive=True,
                                placeholder='Здесь появится распознанный текст.',
                            )
                    with gr.Row():
                        file_save_btn          = gr.Button('💾 Сохранить',     variant='secondary')
                        file_download_json_btn = gr.Button('↓ Скачать JSON',   variant='secondary')

                # Tab: folder/index
                with gr.Tab('Папка / индекс'):
                    with gr.Row(elem_classes='upload-toolbar'):
                        folder_input = gr.Textbox(
                            label='Путь к папке',
                            placeholder=r'C:\Users\user\Desktop\docs',
                            scale=5,
                        )
                        with gr.Column(scale=2, min_width=180):
                            folder_fmt = gr.Radio(['Plain text', 'JSON'], value='Plain text', label='Формат')
                            with gr.Row():
                                folder_run_btn  = gr.Button('▶ Индексировать папку', variant='primary', scale=3)
                                folder_stop_btn = gr.Button('⏹ Стоп', variant='stop', scale=1, visible=False)
                            load_saved_btn     = gr.Button('↺ Использовать сохраненное', variant='secondary', visible=False)
                            saved_index_status = gr.Markdown('', elem_classes='status-md', visible=False)

                    folder_stats       = gr.Markdown('', elem_classes='status-md', visible=False)
                    folder_live_status = gr.Markdown('', elem_classes='status-md', visible=False)
                    folder_progress    = gr.Slider(label='Прогресс OCR', minimum=0, maximum=100, value=0, step=0.1, interactive=False, visible=False)

                    with gr.Column(visible=False) as folder_search_row:
                        indexed_docs = gr.Dropdown(label='Документы в индексе', choices=[], visible=False)

                    # Поиск по индексу убран. Скрытые компоненты оставлены только для совместимости с outputs Gradio.
                    search_q       = gr.Textbox(label='Поиск по всем файлам', visible=False)
                    search_btn     = gr.Button('Найти', visible=False)
                    search_mode    = gr.Radio(['morph', 'exact'], value='morph', label='Режим поиска', visible=False)
                    search_results = gr.Dropdown(label='Результаты поиска', choices=[], visible=False)

                    folder_export = gr.File(label='Файл', visible=False)
                    folder_action = gr.Markdown('', elem_classes='status-md', visible=False)

                    with gr.Row(elem_classes='main-panels'):
                        with gr.Column(scale=10, min_width=300, elem_classes='panel-doc'):
                            folder_doc_panel = gr.HTML(_panel_empty_doc())
                        with gr.Column(scale=12, min_width=300, elem_classes='panel-text'):
                            folder_text = gr.Textbox(
                                label='Текст OCR', elem_id='ocr-text-editor-folder',
                                value='', lines=28, max_lines=36, interactive=True,
                                placeholder='Здесь появится распознанный текст.',
                            )
                            folder_search_result_panel = gr.HTML('', visible=False)
                    with gr.Row():
                        folder_save_btn          = gr.Button('💾 Сохранить индекс', variant='secondary')
                        folder_download_json_btn = gr.Button('↓ Скачать JSON',      variant='secondary')

        # Timers
        file_timer   = gr.Timer(value=0.4, active=True)
        folder_timer = gr.Timer(value=0.4, active=True)

        # State: remembers the last search query so open_folder_doc can highlight
        folder_last_query = gr.State("")

        # Output lists
        FILE_OUTS = [
            file_text, file_doc_panel, file_stats, file_export, file_action,
            file_search_q, file_search_mode, file_search_btn,
            file_search_preview, file_search_status,
            file_stop_btn,
        ]
        FOLDER_OUTS = [
            folder_text, folder_doc_panel, folder_stats, indexed_docs,
            search_results, folder_export, search_q, search_mode, search_btn,
            folder_action, saved_index_status, load_saved_btn,
            folder_search_row, folder_stop_btn, folder_search_result_panel,
        ]

        # Event wiring
        file_input.change(reset_single_file, inputs=[file_input], outputs=FILE_OUTS)
        file_ocr_event = file_run_btn.click(
            run_single_file,
            inputs=[file_input] + engine_inputs + [file_fmt],
            outputs=FILE_OUTS,
            show_progress='full',
        )
        file_stop_btn.click(fn=None, cancels=[file_ocr_event], outputs=[file_stop_btn])
        file_save_btn.click(save_single_file, inputs=[file_text, file_fmt], outputs=[file_action, file_export])
        file_download_json_btn.click(download_single_json, inputs=[file_text], outputs=[file_export])
        file_search_btn.click(search_single_file, inputs=[file_search_q, file_search_mode], outputs=[file_search_preview, file_search_status])
        file_search_q.submit(search_single_file, inputs=[file_search_q, file_search_mode], outputs=[file_search_preview, file_search_status])

        folder_input.change(reset_folder, inputs=[folder_input], outputs=FOLDER_OUTS)
        folder_input.change(_check_saved_index, inputs=[folder_input], outputs=[saved_index_status, load_saved_btn])
        folder_ocr_event = folder_run_btn.click(
            run_folder,
            inputs=[folder_input] + engine_inputs + [folder_fmt],
            outputs=FOLDER_OUTS,
            show_progress='full',
        )
        folder_stop_btn.click(fn=None, cancels=[folder_ocr_event], outputs=[folder_stop_btn])
        load_saved_btn.click(load_saved_index, inputs=[folder_input, folder_fmt], outputs=FOLDER_OUTS)

        # Search across all docs - stores query in State
        search_btn.click(
            search_folder,
            inputs=[search_q, search_mode],
            outputs=[search_results, folder_stats, folder_last_query],
        )
        search_q.submit(
            search_folder,
            inputs=[search_q, search_mode],
            outputs=[search_results, folder_stats, folder_last_query],
        )

        # Selecting a search result -> open doc with highlighted matches
        search_results.change(
            open_folder_doc,
            inputs=[search_results, folder_fmt, folder_last_query],
            outputs=[folder_doc_panel, folder_text, folder_stats, search_results, folder_search_result_panel],
        )

        # Selecting a doc from the index browser (no query -> no highlights)
        indexed_docs.change(
            open_folder_doc,
            inputs=[indexed_docs, folder_fmt, folder_last_query],
            outputs=[folder_doc_panel, folder_text, folder_stats, search_results, folder_search_result_panel],
        )

        folder_text.change(sync_folder_text, inputs=[folder_text, folder_fmt], outputs=[])
        folder_save_btn.click(save_folder, inputs=[folder_text, folder_fmt], outputs=[folder_action, folder_export])
        folder_download_json_btn.click(download_folder_json, inputs=[folder_text], outputs=[folder_export])

        # Timers
        file_timer.tick(_poll_file_progress,   inputs=[], outputs=[file_live_status,   file_progress])
        folder_timer.tick(_poll_folder_progress, inputs=[], outputs=[folder_live_status, folder_progress])

    return demo.queue()


#  LAUNCH

def launch(share: bool = False, port: int = 7860) -> None:
    root = str(Path(__file__).resolve().parent.parent)
    _build_interface().launch(
        share=share,
        server_port=port,
        allowed_paths=[root],
    )


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    force=True,
)
