from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator, Optional

import cv2
import numpy as np
import pandas as pd
import pytesseract

logger = logging.getLogger(__name__)

SUPPORTED_EXT = {".pdf", ".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}
if getattr(sys, "frozen", False):
    app_dir = Path(sys.executable).resolve().parent
    pytesseract.pytesseract.tesseract_cmd = str(app_dir / "Tesseract-OCR" / "tesseract.exe")
else:
    pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

DEFAULT_LANG = "rus+kaz"
UPSCALE_TARGET_WIDTH = 2800
MIN_WORD_CONF_SOFT = 0
TESS_CONFIGS = [
    "--oem 3 --psm 6",
    "--oem 3 --psm 4",
    "--oem 3 --psm 11",
]

_OCR_ARTIFACT_RULES: list[tuple[re.Pattern, str]] = [
    (re.compile(r'(?<![А-Яа-яA-Za-z])(?:Хо|Но|Xo|No)\s*(?:Хо|Но|Xo|No)(?=\s*[\d\-–—]|\b)', re.UNICODE), '№№'),
    (re.compile(r'(?<![А-Яа-яA-Za-z])(?:Хо|Но|Xo|No)\.?\s*(?=\d|\s+\d)', re.UNICODE), '№'),
    (re.compile(r'№\s+№', re.UNICODE), '№№'),
    (re.compile(r'(?<=\d)[lI|](?=\d)', re.UNICODE), '1'),
    (re.compile(r'\b(?:гол|г0д|тод|гоо)\b', re.IGNORECASE | re.UNICODE), 'год'),
    (re.compile(r'\bгод\b\.(?!\s)', re.UNICODE), 'год '),
    (re.compile(r'\[\?\]|\[!\]', re.UNICODE), ''),
    (re.compile(r'\bСм\.\s*де-\s*[|I1]?', re.IGNORECASE | re.UNICODE), 'См. дело'),
    (re.compile(r'\bло\s*№\s*(\d+)', re.IGNORECASE | re.UNICODE), r'ло №\1'),
]

_WORD_EXACT_FIXES: dict[str, str] = {
    "ХоХо": "№№", "НоНо": "№№", "XoXo": "№№", "NoNo": "№№",
    "Хо": "№", "Но": "№", "Xo": "№", "No": "№",
}

_WORD_PREFIX_FIXES: list[tuple[str, str]] = [
    ("ХоХо", "№№"), ("НоНо", "№№"), ("XoXo", "№№"), ("NoNo", "№№"),
    ("Хо", "№"), ("Но", "№"), ("Xo", "№"), ("No", "№"),
]

_DOC_RANGE_RE = re.compile(
    r'№{1,2}\s*\d+[а-яА-Яa-zA-Z]?\s*[–—\-]+\s*\d+[а-яА-Яa-zA-Z]?',
    re.UNICODE,
)


def fix_ocr_artifacts(text: str) -> str:
    if not text:
        return text
    for pat, rep in _OCR_ARTIFACT_RULES:
        text = pat.sub(rep, text)
    return text


def fix_ocr_word(word: str) -> str:
    if not word:
        return word
    if word in _WORD_EXACT_FIXES:
        return _WORD_EXACT_FIXES[word]
    for wrong, right in _WORD_PREFIX_FIXES:
        if word.startswith(wrong) and len(word) > len(wrong):
            suffix = word[len(wrong):]
            if suffix and (suffix[0].isdigit() or suffix[0] in '-–—'):
                return right + suffix
    return word


YEAR_ONLY_RE = re.compile(r"^\s*((?:19|20)\d{2})\s*(?:г(?:од)?\.?)?\s*$", re.IGNORECASE)
SHORT_YEAR_G_RE = re.compile(r"^\s*(?:19|20)\d{2}\s*г\.?\s*$", re.IGNORECASE)
DATE_RE = re.compile(r"\b\d{2}\.\d{2}\.\d{4}\b")
_NOISE_PFX_RE = re.compile(r'^[\s|"\'`\[{(—–\-\.]+')
_ALPHA_CYR_LAT = re.compile(r"[A-Za-zА-Яа-яЁёӘәҒғҚқҢңӨөҰұҮүҺһІі]")

DATE_LIKE_RE = re.compile(r"\b(\d{1,2})[.\,юЮяЯ](\d{2})[.\,юЮяЯ](\d{4})\b")

_YEAR_LEADING_RE = re.compile(r'^\s*((?:19|20)\d{2})\s*(?:г(?:од)?\.?)?\s+', re.IGNORECASE)
_YEAR_LEAKED_RE = re.compile(r'\s*((?:19|20)\d{2})\s*(?:г(?:од)?\.?)?\s*$', re.IGNORECASE)

_RU_MONTHS_PAT = (
    r"январ[яь]|феврал[яь]|март[а]?|апрел[яь]|ма[яй]|июн[яь]"
    r"|июл[яь]|август[а]?|сентябр[яь]|октябр[яь]|ноябр[яь]|декабр[яь]"
)
RU_DATE_RE = re.compile(
    r"(?:\[)?(\d{1,2})(?:\])?\s+(" + _RU_MONTHS_PAT + r")\s+(\d{4})\s*г\.?",
    re.IGNORECASE,
)
_RU_MONTH_MAP = {
    "янв": "01", "фев": "02", "мар": "03", "апр": "04",
    "май": "05", "мая": "05", "июн": "06", "июл": "07",
    "авг": "08", "сен": "09", "окт": "10", "ноя": "11", "дек": "12",
}

_TRAILING_PREP_RE = re.compile(
    r'\b(за|в|на|с|по|до|из|к|у|от|для|при|года|г\.?)\s*$',
    re.IGNORECASE | re.UNICODE,
)

HEADER_PATTERNS = [
    r"заголовок дел", r"заголовок дела", r"крайние даты",
    r"кол-во листов", r"количество листов", r"примечание",
    r"индекс дела", r"№\s*п\.?\s*п",
]

BOTTOM_NOISE_PHRASES = [
    "в данную опись внесено", "литерные номера", "пропущенные номера",
    "утверждено", "одобрено", "заведующая сектором", "кадровой работы",
    "номера - нет", "номеров - нет",
]

EXCEL_COLUMNS_RU: dict[str, str] = {
    "source_file": "Файл",
    "num": "№ дела",
    "case_index": "Индекс дела",
    "title": "Наименование дела",
    "date_from": "Начальная дата (дд.мм.гг)",
    "date_to": "Конечная дата (дд.мм.гг)",
    "sheets": "Количество листов",
    "note": "Примечание",
}

_FALLBACK_BOUNDARIES_5COL = [0.13, 0.68, 0.84, 0.92]
_FALLBACK_BOUNDARIES_6COL = [0.09, 0.20, 0.68, 0.84, 0.92]

_CONF_FULL_HEADER = 1.00
_CONF_IMAGE_LINES = 0.90
_CONF_NUMERIC_HDR = 0.75
_CONF_WORD_GAP = 0.65
_CONF_CARRIED = 0.60
_CONF_FALLBACK = 0.30

_SAVED_LAYOUT_FILE = "_column_layouts.json"


# data structures

@dataclass
class RowRecord:
    source_file: str
    page: int
    year_section: str
    num: str = ""
    case_index: str = ""
    title: str = ""
    dates_raw: str = ""
    sheets: str = ""
    note: str = ""
    _line_count: int = field(default=0, repr=False, compare=False)


@dataclass
class TableLayout:
    ncols: int
    boundaries: list[float]
    header_line_idx: int = -1
    detection_method: str = "fallback"
    confidence: float = 0.30

    @property
    def has_case_index(self) -> bool:
        return self.ncols == 6

    @property
    def col_names(self) -> list[str]:
        if self.ncols == 6:
            return ["num", "case_index", "title", "dates", "sheets", "note"]
        return ["num", "title", "dates", "sheets", "note"]


@dataclass
class HeaderInfo:
    kind: str
    line_idx: int = -1
    ncols: int = 5
    confidence: float = 0.0


# text utilities

def normalize_spaces(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip()


def strip_noise_prefix(text: str) -> str:
    return _NOISE_PFX_RE.sub("", str(text or "")).strip()


def _normalize_date_digits(text: str) -> str:
    text = re.sub(r'(?<=\d)[Oo](?=\d)', '0', text)
    text = re.sub(r'(?<=\d)[lI|](?=\d)', '1', text)
    text = re.sub(r'\bO(\d[.\,юЮ])', r'0\1', text)
    return text


def normalize_ru_dates(text: str) -> str:
    text = str(text or "")
    text = _normalize_date_digits(text)
    text = re.sub(r'\[(\d{1,2})\]', r'\1', text)
    text = re.sub(r'\[\?\]', '', text)
    text = DATE_LIKE_RE.sub(
        lambda m: f"{m.group(1).zfill(2)}.{m.group(2)}.{m.group(3)}",
        text,
    )

    def _r(m: re.Match) -> str:
        day = m.group(1).zfill(2)
        mon = m.group(2)[:3].lower()
        return day + "." + _RU_MONTH_MAP.get(mon, "00") + "." + m.group(3)

    return RU_DATE_RE.sub(_r, text)


def normalize_ocr_year_text(text: str) -> str:
    t = normalize_spaces(text)
    low = " " + t.lower()
    for bad, good in {" гол": " год", " гoд": " год", " roa": " год",
                      " rод": " год", " тод": " год", " god": " год",
                      " гөд": " год", " гоо": " год"}.items():
        low = low.replace(bad, good)
    return normalize_spaces(low)


def normalize_case_index(text: str) -> str:
    text = normalize_spaces(text)
    text = text.replace("—", "-").replace("–", "-").replace("−", "-")
    text = re.sub(r"\s*-\s*", "-", text)
    text = re.sub(r"[|]", "", text)
    return normalize_spaces(text)


def looks_like_case_index(text: str) -> bool:
    t = normalize_case_index(text)
    if not t:
        return False
    return any(re.fullmatch(p, t) for p in [
        r"^\d{1,4}$", r"^\d{1,4}-\d{1,4}$",
        r"^\d{1,4}[а-яА-Яa-zA-Z]$", r"^\d{1,4}-\d{1,4}[а-яА-Яa-zA-Z]$",
        r"^[IVXLCDM]+$",
    ])


_GARBAGE_SIGNAL_RE = re.compile(
    r'(?:(.)\1{3,}|(?:(.{1,2})\2){4,}|\s=\s)',
    re.UNICODE,
)
_GARBAGE_WINDOW = 14
_GARBAGE_FREQ = 0.85


def _garbage_start(text: str) -> int:
    protected = DATE_RE.sub(lambda m: 'A' * len(m.group()), text)
    protected = _DOC_RANGE_RE.sub(lambda m: 'A' * len(m.group()), protected)
    m = _GARBAGE_SIGNAL_RE.search(protected)
    fast = m.start() if m else len(protected)

    for i in range(len(protected) - _GARBAGE_WINDOW + 1):
        chunk = protected[i:i + _GARBAGE_WINDOW].replace(" ", "")
        if not chunk:
            continue
        if max(chunk.count(c) for c in set(chunk)) / len(chunk) >= _GARBAGE_FREQ:
            return min(fast, i)

    return fast


def _truncate_at_garbage(text: str) -> str:
    return text
    idx = _garbage_start(text)
    return text[:idx].rstrip(" ,-–—:;")


def normalize_inventory_title(text: str) -> str:
    text = fix_ocr_artifacts(normalize_spaces(text))
    text = _truncate_at_garbage(text)
    text = re.sub(r"[|\[\]]+", " ", text)
    text = re.sub(r"^[\s—–\-]+", "", text)
    text = re.sub(r"[\s—–\-]+$", "", text)
    text = re.sub(r"№\s+(?=\d)", "№", text)
    text = re.sub(r"\s*-\s*", " - ", text)
    return normalize_spaces(text)


def clean_sheets(text: str) -> str:
    text = normalize_spaces(text)
    if not text:
        return ""
    for bad, good in {"O": "0", "o": "0", "О": "0", "о": "0", "l": "1", "I": "1",
                      "|": "1", "!": "1", "S": "5", "s": "5", "B": "8",
                      "б": "6", "G": "6", "Z": "2", "z": "2", "q": "9", "g": "9"}.items():
        text = text.replace(bad, good)
    nums = re.findall(r"\d{1,4}", text)
    valid = [str(int(n)) for n in nums if 1 <= int(n) <= 9999]
    return valid[-1] if valid else ""


_NOTE_VALID_PATTERNS: list[re.Pattern] = [
    re.compile(r"^[Сс]м\.?\s", re.UNICODE),
    re.compile(r"подлинни", re.IGNORECASE | re.UNICODE),
    re.compile(r"копи", re.IGNORECASE | re.UNICODE),
    re.compile(r"утрач", re.IGNORECASE | re.UNICODE),
    re.compile(r"перепл", re.IGNORECASE | re.UNICODE),
    re.compile(r"не\s+закон", re.IGNORECASE | re.UNICODE),
    re.compile(r"незакон", re.IGNORECASE | re.UNICODE),
    re.compile(r"ориг", re.IGNORECASE | re.UNICODE),
    re.compile(r"дубл", re.IGNORECASE | re.UNICODE),
]
_MIN_CYR_RUN = 4
_CYR_RUN_RE = re.compile(r"[А-Яа-яЁёӘәҒғҚқҢңӨөҰұҮүҺһІі]{%d,}" % _MIN_CYR_RUN, re.UNICODE)


def _is_doc_range(text: str) -> bool:
    t = normalize_spaces(text)
    if not t:
        return False
    return bool(_DOC_RANGE_RE.search(t)) and not _CYR_RUN_RE.search(t) and len(t) < 40


def clean_note(text: str) -> str:
    t = normalize_spaces(fix_ocr_artifacts(text or ""))
    if not t:
        return ""
    if re.fullmatch(r"[|I\[\]l\s\-–—\.\"\'`]+", t):
        return ""
    if re.fullmatch(r"\d{1,4}", t):
        return ""
    if len(t) <= 2:
        return ""
    if _is_doc_range(t):
        return ""
    for pat in _NOTE_VALID_PATTERNS:
        if pat.search(t):
            return _truncate_at_garbage(t)
    stripped = t.replace(" ", "")
    if len(stripped) > 6:
        max_freq = max(stripped.count(c) for c in set(stripped)) / len(stripped)
        if max_freq > 0.35:
            return ""
    if _CYR_RUN_RE.search(t):
        t = _truncate_at_garbage(t)
        return t if len(t) >= 3 else ""
    return ""


def extract_all_dates(text: str) -> list[str]:
    text = normalize_ru_dates(text)
    dates = DATE_RE.findall(text)
    return sorted(set(dates), key=lambda d: tuple(map(int, d.split(".")[::-1])))


def parse_dates(dates_raw: str, title_text: str = "") -> tuple[str, str]:
    dates = extract_all_dates(dates_raw)
    if len(dates) >= 2:
        return dates[0], dates[1]
    if len(dates) == 1:
        if title_text:
            extended = extract_all_dates(dates_raw + " " + title_text)
            if len(extended) >= 2:
                return extended[0], extended[1]
        return dates[0], ""
    if title_text:
        title_dates = extract_all_dates(title_text)
        if len(title_dates) >= 2:
            return title_dates[0], title_dates[1]
        if len(title_dates) == 1:
            return title_dates[0], ""
    return "", ""


def merge_hyphenated_tokens(tokens: list[str]) -> list[str]:
    if not tokens:
        return tokens
    out: list[str] = []
    i = 0
    while i < len(tokens):
        cur = tokens[i]
        if cur.endswith("-") and i + 1 < len(tokens):
            stem = cur[:-1]
            nxt = tokens[i + 1]
            if bool(_ALPHA_CYR_LAT.search(stem)) and not stem.isdigit() \
                    and bool(_ALPHA_CYR_LAT.match(nxt[0])) if nxt else False:
                out.append(stem + nxt)
                i += 2
                continue
        out.append(cur)
        i += 1
    return out


def line_to_text(line: list[dict]) -> str:
    tokens = [fix_ocr_word(str(w["text"])) for w in line if str(w["text"]).strip()]
    tokens = merge_hyphenated_tokens(tokens)
    return fix_ocr_artifacts(normalize_spaces(" ".join(tokens)))


def smart_join_text(a: str, b: str) -> str:
    a = normalize_spaces(a)
    b = normalize_spaces(b)
    if not a:
        return b
    if not b:
        return a
    if (re.search(r"[A-Za-zА-Яа-яЁёӘәҒғҚқҢңӨөҰұҮүҺһІі]-$", a)
            and re.match(r"^[A-Za-zА-Яа-яЁёӘәҒғҚқҢңӨөҰұҮүҺһІі]", b)):
        return a[:-1] + b
    return a + " " + b


_YEAR_AFTER_CONNECTOR_RE = re.compile(
    r'\b(?:за|в|на|с|по|до|из|к|у|от|для|при)\s+(?:19|20)\d{2}(?:\s*г(?:од)?\.?)?\s*$',
    re.IGNORECASE | re.UNICODE,
)


def clean_title_final(title: str) -> str:
    title = fix_ocr_artifacts(normalize_spaces(title))
    title = _truncate_at_garbage(title)
    title = re.sub(r"\s*-\s*-\s*", " ", title)
    return title.strip()


def is_line_centered(line: list[dict], page_width: int, tolerance: float = 0.22) -> bool:
    if not line:
        return False
    x_min = min(float(w["left"]) for w in line) / max(page_width, 1)
    x_max = max(float(w["right"]) for w in line) / max(page_width, 1)
    return abs((x_min + x_max) / 2.0 - 0.5) <= tolerance


def _could_be_truncated_num(num: int, last_num: int) -> bool:
    if num <= 0 or last_num <= 0:
        return False
    if num < 10 and num * 10 + 9 > last_num:
        return True
    if 10 <= num < 100 and num * 10 + 9 > last_num:
        return True
    return False


# row-number helpers

def _get_first_column_text(line: list[dict], layout: TableLayout, page_width: int) -> str:
    if not layout.boundaries:
        return ""
    first_b = layout.boundaries[0]
    words = [
        fix_ocr_word(str(w["text"]))
        for w in sorted(line, key=lambda x: float(x["left"]))
        if float(w["x_center"]) / max(page_width, 1) < first_b
    ]
    return normalize_spaces(" ".join(words))


def _parse_row_num(col_text: str) -> Optional[int]:
    clean = strip_noise_prefix(col_text)
    clean = normalize_spaces(clean)
    if not clean:
        return None
    if re.match(r"^\d{1,2}[./]\d{1,2}[./]\d{2,4}", clean):
        return None
    clean = re.sub(r"[,;)\]]+$", ".", clean)
    m = re.match(r"^(\d{1,4})[.\s]?\s*$", clean)
    if not m:
        return None
    n = int(m.group(1))
    if 1900 <= n <= 2099:
        return None
    return n


def is_plausible_next_num(num: int, last_num: Optional[int]) -> bool:
    if num <= 0:
        return False
    if last_num is None:
        return True
    if num <= last_num:
        return False
    if num > last_num + 10:
        return False
    return True


def looks_like_header(text: str) -> bool:
    low = normalize_spaces(text).lower()
    hits = sum(1 for p in HEADER_PATTERNS if re.search(p, low))
    return hits >= 2 or "п.п." in low or "п/п" in low


def looks_like_meta(text: str) -> bool:
    low = normalize_spaces(text).lower()
    if any(re.search(rf"^\s*{p}\b", low) for p in ["утверждаю", "директор", "заведующ", "подпись"]):
        return True
    if re.search(r"_{5,}", text):
        return True
    if re.search(r"[А-ЯA-Z]\.[А-ЯA-Z]\.", text) and len(normalize_spaces(text)) < 40:
        return True
    return False


def is_hard_table_footer(text: str) -> bool:
    low = normalize_spaces(text).lower()
    return any(p in low for p in BOTTOM_NOISE_PHRASES)


def should_be_year_line(text: str) -> Optional[str]:
    clean = strip_noise_prefix(normalize_ocr_year_text(text))
    if not clean:
        return None
    m = YEAR_ONLY_RE.match(clean)
    if not m:
        return None
    leftover = YEAR_ONLY_RE.sub("", clean).strip()
    if _ALPHA_CYR_LAT.search(leftover):
        return None
    return m.group(1)


def line_is_pure_noise(text: str) -> bool:
    t = normalize_spaces(text)
    if not t:
        return True
    if re.fullmatch(r"[|I\[\]l\s\-–—]+", t):
        return True
    #if len(t) <= 2 and not t.isdigit():
        return True
    if looks_like_header(t) or looks_like_meta(t):
        return True
    return False


# saved layout loader

def _load_saved_layout(source_file: str, page_num: int, layout_dir: str) -> Optional[TableLayout]:
    try:
        lf = Path(layout_dir) / _SAVED_LAYOUT_FILE
        if not lf.exists():
            return None
        with open(lf, encoding="utf-8") as f:
            data = json.load(f)
        fname = Path(source_file).name
        saved = data.get(fname, {}).get(str(page_num))
        if isinstance(saved, dict):
            bounds = saved.get("bounds", [])
        else:
            bounds = saved
        if not bounds or not isinstance(bounds, list):
            return None
        ncols = len(bounds) + 1
        return TableLayout(
            ncols=ncols,
            boundaries=[float(b) for b in bounds],
            header_line_idx=-1,
            detection_method="manual_editor",
            confidence=1.10,
        )
    except Exception as exc:
        logger.warning("Не удалось загрузить разметку: %s", exc)
        return None


def _load_saved_angle(source_file: str, page_num: int, layout_dir: str) -> float:
    try:
        lf = Path(layout_dir) / _SAVED_LAYOUT_FILE
        if not lf.exists():
            return 0.0
        with open(lf, encoding="utf-8") as f:
            data = json.load(f)
        fname = Path(source_file).name
        saved = data.get(fname, {}).get(str(page_num))
        if isinstance(saved, dict):
            return float(saved.get("angle", 0.0))
    except Exception as exc:
        logger.warning("Не удалось загрузить угол поворота: %s", exc)
    return 0.0

def _load_skip_ocr(source_file: str, page_num: int, layout_dir: str) -> bool:
    try:
        lf = Path(layout_dir) / _SAVED_LAYOUT_FILE
        if not lf.exists():
            return False

        with open(lf, encoding="utf-8") as f:
            data = json.load(f)

        fname = Path(source_file).name
        saved = data.get(fname, {}).get(str(page_num))

        if isinstance(saved, dict):
            return bool(saved.get("skip_ocr", False))

    except Exception as exc:
        logger.warning("Не удалось проверить skip_ocr: %s", exc)

    return False

def rotate_image_by_angle(image_bgr: np.ndarray, angle: float) -> np.ndarray:
    if not angle:
        return image_bgr
    angle = angle % 360
    if angle == 90:
        return cv2.rotate(image_bgr, cv2.ROTATE_90_COUNTERCLOCKWISE)
    if angle == 270:
        return cv2.rotate(image_bgr, cv2.ROTATE_90_CLOCKWISE)
    if angle == 180:
        return cv2.rotate(image_bgr, cv2.ROTATE_180)
    h, w = image_bgr.shape[:2]
    center = (w / 2, h / 2)
    matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    cos = abs(matrix[0, 0])
    sin = abs(matrix[0, 1])
    new_w = int((h * sin) + (w * cos))
    new_h = int((h * cos) + (w * sin))
    matrix[0, 2] += (new_w / 2) - center[0]
    matrix[1, 2] += (new_h / 2) - center[1]
    return cv2.warpAffine(
        image_bgr, matrix, (new_w, new_h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(255, 255, 255),
    )


# image loading

def load_pages(path: str) -> Iterator[tuple[np.ndarray, str]]:
    p = Path(path).expanduser().resolve()
    ext = p.suffix.lower()
    if ext == ".pdf":
        try:
            import fitz
            doc = fitz.open(str(p))
            with doc:
                for i in range(doc.page_count):
                    page = doc.load_page(i)
                    pix = page.get_pixmap(matrix=fitz.Matrix(2.2, 2.2), alpha=False)
                    arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
                    img = cv2.cvtColor(arr, cv2.COLOR_RGBA2BGR if pix.n == 4 else cv2.COLOR_RGB2BGR)
                    yield img, f"{p.name} p{i + 1}"
        except ImportError:
            logger.error("PDF требует PyMuPDF")
        return
    if ext in {".tif", ".tiff"}:
        from PIL import Image, ImageSequence
        with Image.open(str(p)) as im:
            for i, frame in enumerate(ImageSequence.Iterator(im), start=1):
                arr = np.array(frame.convert("RGB"))
                yield cv2.cvtColor(arr, cv2.COLOR_RGB2BGR), f"{p.name} f{i}"
        return
    img = cv2.imread(str(p))
    if img is None:
        logger.warning("Невозможно прочитать: %s", p)
        return
    yield img, p.name


# OCR

def maybe_upscale(image: np.ndarray) -> np.ndarray:
    h, w = image.shape[:2]
    if w >= UPSCALE_TARGET_WIDTH:
        return image
    scale = UPSCALE_TARGET_WIDTH / max(w, 1)
    return cv2.resize(image, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_CUBIC)


def preprocess_variants(image_bgr: np.ndarray) -> list[np.ndarray]:
    img = maybe_upscale(image_bgr)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    den = cv2.fastNlMeansDenoising(gray, h=4)
    bg = cv2.GaussianBlur(den, (71, 71), 0)
    norm = np.clip(cv2.divide(den.astype(np.float32), bg.astype(np.float32) + 1e-6) * 210, 0, 255).astype(np.uint8)
    clahe = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(8, 8))
    v1 = clahe.apply(norm)
    v2 = cv2.adaptiveThreshold(den, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 41, 15)
    _, v3 = cv2.threshold(den, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return [v1, v2, v3]


def run_tesseract_data(image: np.ndarray, lang: str, config: str) -> pd.DataFrame:
    df = pytesseract.image_to_data(image, lang=lang, config=config,
                                   output_type=pytesseract.Output.DATAFRAME)
    if df is None or df.empty:
        return pd.DataFrame()
    df = df.dropna(subset=["text"]).copy()
    df["text"] = df["text"].astype(str).str.strip()
    df = df[df["text"] != ""].copy()
    if df.empty:
        return pd.DataFrame()
    df["text"] = df["text"].apply(fix_ocr_word)
    df["conf"] = pd.to_numeric(df.get("conf", pd.Series([-1] * len(df))),
                                errors="coerce").fillna(-1)
    for col in ["left", "top", "width", "height", "line_num", "block_num", "par_num"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)
        else:
            df[col] = 0
    df["right"] = df["left"] + df["width"]
    df["bottom"] = df["top"] + df["height"]
    df["x_center"] = df["left"] + df["width"] / 2
    df["y_center"] = df["top"] + df["height"] / 2
    return df.reset_index(drop=True)


def score_ocr_df(df: pd.DataFrame) -> float:
    if df.empty:
        return -1.0
    texts = df["text"].astype(str)
    conf = df["conf"].clip(lower=-1).fillna(-1)
    return float(texts.str.len().sum()
                 + (conf[conf >= 0].mean() if (conf >= 0).any() else 0) * 10
                 - (texts.str.len() <= 1).mean() * 20)


def ocr_words_multi(image_bgr: np.ndarray, lang: str) -> pd.DataFrame:
    candidates: list[pd.DataFrame] = []
    for prep in preprocess_variants(image_bgr):
        for cfg in TESS_CONFIGS:
            df = run_tesseract_data(prep, lang=lang, config=cfg)
            if not df.empty:
                candidates.append(df)
    if not candidates:
        return pd.DataFrame()
    best = max(candidates, key=score_ocr_df)
    best = best[best["conf"] >= MIN_WORD_CONF_SOFT].copy()
    return best.reset_index(drop=True) if not best.empty else pd.DataFrame()


def group_words_into_lines(words: pd.DataFrame, y_tol_base: int = 16) -> list[list[dict]]:
    if words.empty:
        return []
    items = words.sort_values(["y_center", "left"]).to_dict("records")
    heights = [float(x["height"]) for x in items if float(x["height"]) > 0]
    median_h = np.median(heights) if heights else 20
    y_tol = int(max(y_tol_base, round(median_h * 0.6)))
    lines: list[list[dict]] = []
    for item in items:
        y = float(item["y_center"])
        best_idx = min(
            (idx for idx, line in enumerate(lines)
             if abs(y - float(np.mean([float(x["y_center"]) for x in line]))) <= y_tol),
            key=lambda idx: abs(y - float(np.mean([float(x["y_center"]) for x in lines[idx]]))),
            default=-1
        )
        if best_idx >= 0:
            lines[best_idx].append(item)
        else:
            lines.append([item])
    for line in lines:
        line.sort(key=lambda x: float(x["left"]))
    lines.sort(key=lambda ln: float(np.mean([float(x["y_center"]) for x in ln])))
    return lines


def detect_table_band(words: pd.DataFrame, page_h: int) -> tuple[int, int]:
    if words.empty:
        return 0, page_h
    top = int(min(page_h * 0.03, max(0, words["top"].min() - 15)))
    bottom = int(max(page_h * 0.97, min(page_h, words["bottom"].max() + 15)))
    return max(0, top), min(page_h, bottom)


def detect_bottom_cutoff(lines: list[list[dict]], page_h: int) -> int:
    cutoff = page_h
    for line in lines:
        txt = normalize_spaces(line_to_text(line)).lower()
        y_top = int(min(float(x["top"]) for x in line))
        if y_top < page_h * 0.65:
            continue
        if is_hard_table_footer(txt):
            cutoff = min(cutoff, y_top - 10)
    return cutoff


# HEADER DETECTION

def _extract_numeric_tokens_from_line(line: list[dict]) -> list[int]:
    OCR_DIG = {"l": "1", "I": "1", "|": "1", "Z": "2", "z": "2", "S": "5", "s": "5"}
    toks: list[int] = []
    for w in sorted(line, key=lambda x: float(x["left"])):
        txt = normalize_spaces(str(w["text"])).strip(".|,;:[]()")
        txt = OCR_DIG.get(txt, txt)
        if re.fullmatch(r"[1-6]", txt):
            toks.append(int(txt))
    return toks


def _find_full_header(lines: list[list[dict]]) -> Optional[HeaderInfo]:
    for start in range(min(50, len(lines))):
        window = lines[start: start + 4]
        joined = " | ".join(normalize_spaces(line_to_text(ln)).lower() for ln in window if ln)
        score = 0
        if "заголов" in joined: score += 2
        if "крайн" in joined or "дат" in joined: score += 2
        if "лист" in joined or "кол" in joined: score += 2
        if "примеч" in joined: score += 2
        if "индекс" in joined: score += 2
        if any(k in joined for k in ("№", "п/п", "п.п", "пп")): score += 1
        ncols = 6 if "индекс" in joined else 5
        for ln in window:
            toks = _extract_numeric_tokens_from_line(ln)
            if toks == [1, 2, 3, 4, 5, 6]:
                ncols = 6
                score += 1
            elif toks == [1, 2, 3, 4, 5]:
                score += 1
        if score >= 4:
            return HeaderInfo(kind="full_header", line_idx=start, ncols=ncols, confidence=1.0)
    return None


def _find_top_numeric_header(lines: list[list[dict]], page_height: int) -> Optional[HeaderInfo]:
    for idx, line in enumerate(lines[:25]):
        if not line:
            continue
        y_top = min(float(w["top"]) for w in line)
        if y_top > page_height * 0.22:
            continue
        raw = normalize_spaces(line_to_text(line)).lower()
        if sum(1 for kw in ("заголов", "крайн", "дат", "лист", "кол", "примеч", "индекс") if kw in raw) >= 2:
            continue
        toks = _extract_numeric_tokens_from_line(line)
        if toks == [1, 2, 3, 4, 5]:
            return HeaderInfo(kind="top_numeric_header", line_idx=idx, ncols=5, confidence=0.80)
        if toks == [1, 2, 3, 4, 5, 6]:
            return HeaderInfo(kind="top_numeric_header", line_idx=idx, ncols=6, confidence=0.80)
    return None


def detect_header_type(lines: list[list[dict]], page_height: int) -> HeaderInfo:
    full = _find_full_header(lines)
    if full:
        return full
    num = _find_top_numeric_header(lines, page_height)
    if num:
        return num
    return HeaderInfo(kind="none", line_idx=-1, ncols=5, confidence=0.0)


# LAYOUT DETECTION

def _detect_from_full_header_and_lines(image_bgr, lines, page_width, header_idx, ncols) -> Optional[TableLayout]:
    if header_idx < 0:
        return None
    raw = normalize_spaces(line_to_text(lines[header_idx])).lower()
    has_text_header = any(kw in raw for kw in ("заголов", "крайн", "дат", "лист", "примеч"))
    h, w = image_bgr.shape[:2]
    band_lines = list(range(header_idx, min(header_idx + 4, len(lines))))
    if header_idx > 0:
        band_lines.append(header_idx - 1)

    ys = [float(x["top"]) for i in band_lines for x in lines[i]]
    bs = [float(x["bottom"]) for i in band_lines for x in lines[i]]
    y1 = int(max(0, min(ys, default=h * 0.10) - 80))
    y2 = int(min(h, max(bs, default=h * 0.45) + 80))

    roi = image_bgr[y1:y2, :]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    _, inv = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    r_ch = image_bgr[y1:y2, :, 2].astype(np.int32)
    g_ch = image_bgr[y1:y2, :, 1].astype(np.int32)
    b_ch = image_bgr[y1:y2, :, 0].astype(np.int32)
    red = (((r_ch - g_ch) > 35) & ((r_ch - b_ch) > 35) & (r_ch > 90)).astype(np.uint8) * 255
    combo = cv2.bitwise_or(inv, red)

    min_vh = max(8, int(roi.shape[0] * 0.20))
    vk = cv2.getStructuringElement(cv2.MORPH_RECT, (1, min_vh))
    vert = cv2.dilate(cv2.morphologyEx(combo, cv2.MORPH_OPEN, vk),
                      cv2.getStructuringElement(cv2.MORPH_RECT, (3, 1)))
    proj = vert.sum(axis=0).astype(float)
    if proj.max() == 0:
        return None

    thresh = proj.max() * 0.06
    min_dist = max(4, int(w * 0.02))
    peaks: list[int] = []
    i = 0
    while i < len(proj):
        if proj[i] >= thresh:
            rs = i
            while i < len(proj) and proj[i] >= thresh:
                i += 1
            center = (rs + i - 1) // 2
            if not peaks or center - peaks[-1] >= min_dist:
                peaks.append(center)
        else:
            i += 1

    interior = [x for x in sorted(peaks) if int(w * 0.03) < x < int(w * 0.97)]
    if len(interior) < ncols - 1:
        return None

    boundaries = [x / w for x in interior[:ncols - 1]]
    confidence = _CONF_FULL_HEADER if has_text_header else _CONF_IMAGE_LINES
    method = "full_textual_header" if has_text_header else "image_lines_header_band"
    return TableLayout(ncols=ncols, boundaries=boundaries, header_line_idx=header_idx,
                       detection_method=method, confidence=confidence)


def _detect_from_word_gaps(words, page_width, ncols, header_y_bottom=0.0,
                            header_line_idx=-1) -> Optional[TableLayout]:
    if words.empty:
        return None
    BINS = 400
    df = words.copy()
    if header_y_bottom > 0:
        df = df[df["y_center"] > header_y_bottom]
    df = df[(df["x_center"] > page_width * 0.02) & (df["x_center"] < page_width * 0.98)]
    if len(df) < 10:
        return None

    hist = np.zeros(BINS, dtype=float)
    for _, row in df.iterrows():
        xc = float(row["x_center"]) / max(page_width, 1)
        xw = float(row["width"]) / max(page_width, 1)
        wt = max(1.0, len(str(row["text"])))
        l = max(0, int((xc - xw / 2) * BINS))
        r = min(BINS, int((xc + xw / 2) * BINS) + 1)
        hist[l:r] += wt

    k = max(1, BINS // 50)
    smooth = np.convolve(hist, np.ones(k) / k, mode="same")
    smooth = smooth / max(float(np.max(smooth)), 1e-9)

    threshold = smooth.mean() * 0.55
    min_valley_width = max(1, BINS // 80)
    in_valley = False
    v_start = 0
    valleys: list[tuple[float, float]] = []

    for xi in range(int(BINS * 0.03), int(BINS * 0.97)):
        if smooth[xi] < threshold and not in_valley:
            in_valley = True
            v_start = xi
        elif (smooth[xi] >= threshold or xi == int(BINS * 0.97) - 1) and in_valley:
            in_valley = False
            if xi - v_start < min_valley_width:
                continue
            vc = (v_start + xi) / 2.0 / BINS
            vd = threshold - smooth[v_start:xi].min()
            if not valleys or vc - valleys[-1][0] > 0.03:
                valleys.append((vc, vd))

    if len(valleys) < ncols - 1:
        return None
    valleys.sort(key=lambda x: -x[1])
    best = sorted([v for v, _ in valleys[:ncols - 1]])

    deduplicated: list[float] = []
    prev = 0.02
    for b in best:
        b = min(max(b, prev + 0.02), 0.97)
        deduplicated.append(b)
        prev = b
    if len(deduplicated) < ncols - 1:
        return None

    return TableLayout(ncols=ncols, boundaries=deduplicated, header_line_idx=header_line_idx,
                       detection_method="word_gap_analysis", confidence=_CONF_WORD_GAP)


def _adapt_layout_to_page(previous, words, page_width, header_y_bottom=0.0,
                           header_line_idx=-1) -> TableLayout:
    base = TableLayout(ncols=previous.ncols, boundaries=list(previous.boundaries),
                       header_line_idx=header_line_idx,
                       detection_method="carried_from_prev_page", confidence=_CONF_CARRIED)
    if words.empty:
        return base
    df = words.copy()
    if header_y_bottom > 0:
        df = df[df["y_center"] > header_y_bottom]
    df = df[(df["x_center"] > page_width * 0.02) & (df["x_center"] < page_width * 0.98)]
    if len(df) < 8:
        return base
    cur_left = float(df["left"].quantile(0.08)) / max(page_width, 1)
    cur_right = float(df["right"].quantile(0.92)) / max(page_width, 1)
    if cur_right <= cur_left:
        return base
    prev_left = max(0.03, min(previous.boundaries)) - 0.02
    prev_right = min(0.97, max(previous.boundaries)) + 0.02
    scale = max(cur_right - cur_left, 1e-6) / max(prev_right - prev_left, 1e-6)
    shift = cur_left - prev_left * scale
    adapted = sorted(min(0.97, max(0.03, b * scale + shift)) for b in previous.boundaries)
    return TableLayout(ncols=previous.ncols, boundaries=adapted, header_line_idx=header_line_idx,
                       detection_method="carried_adapted", confidence=_CONF_CARRIED + 0.03)


def _refine_each_boundary_locally(base, words, page_width, header_y_bottom=0.0,
                                   search_radius=0.045) -> TableLayout:
    if words.empty or not base.boundaries:
        return base
    df = words.copy()
    if header_y_bottom > 0:
        df = df[df["y_center"] > header_y_bottom]
    df = df[(df["x_center"] > page_width * 0.02) & (df["x_center"] < page_width * 0.98)]
    if len(df) < 10:
        return base

    BINS = 500
    hist = np.zeros(BINS, dtype=float)
    for _, row in df.iterrows():
        l = max(0, int(float(row["left"]) / max(page_width, 1) * BINS))
        r = min(BINS, int(float(row["right"]) / max(page_width, 1) * BINS) + 1)
        hist[l:r] += max(1.0, min(len(str(row["text"] or "")), 12))
    k = max(3, BINS // 80)
    smooth = np.convolve(hist, np.ones(k) / k, mode="same")

    new_b: list[float] = []
    for b in base.boundaries:
        c = int(b * BINS)
        r = max(3, int(search_radius * BINS))
        window = smooth[max(0, c - r): min(BINS, c + r + 1)]
        if len(window) == 0:
            new_b.append(b)
            continue
        new_b.append((max(0, c - r) + int(np.argmin(window))) / BINS)

    fixed: list[float] = []
    prev = 0.02
    for b in sorted(new_b):
        b = min(max(b, prev + 0.02), 0.97)
        fixed.append(b)
        prev = b
    if len(fixed) != len(base.boundaries):
        return base
    return TableLayout(ncols=base.ncols, boundaries=fixed, header_line_idx=base.header_line_idx,
                       detection_method=f"{base.detection_method}+local_refine",
                       confidence=max(base.confidence, _CONF_WORD_GAP))


def choose_layout(image_bgr, words, lines, page_width, previous_layout) -> TableLayout:
    page_h = image_bgr.shape[0]
    hinfo = detect_header_type(lines, page_h)
    ncols = hinfo.ncols
    if hinfo.kind == "none" and previous_layout is not None:
        ncols = previous_layout.ncols
    hidx = hinfo.line_idx
    header_y_bottom = max((float(w["bottom"]) for w in lines[hidx]), default=0.0) \
        if 0 <= hidx < len(lines) else 0.0

    candidates: list[TableLayout] = []

    if hinfo.kind == "full_header":
        s1 = _detect_from_full_header_and_lines(image_bgr, lines, page_width, hidx, ncols)
        if s1:
            candidates.append(s1)

    if hinfo.kind in ("top_numeric_header", "none") and previous_layout is not None:
        adapted = _adapt_layout_to_page(previous_layout, words, page_width, header_y_bottom, hidx)
        candidates.append(adapted)

    if not candidates:
        fb = _FALLBACK_BOUNDARIES_5COL if ncols == 5 else _FALLBACK_BOUNDARIES_6COL
        winner = TableLayout(ncols=ncols, boundaries=fb, header_line_idx=hidx,
                             detection_method=f"fallback_{hinfo.kind}", confidence=_CONF_FALLBACK)
    else:
        winner = max(candidates, key=lambda t: t.confidence)

    winner = _refine_each_boundary_locally(winner, words, page_width, header_y_bottom)

    logger.info("  заг=%s | разм=%s | conf=%.2f | ncols=%d | b=%s",
                hinfo.kind, winner.detection_method, winner.confidence,
                winner.ncols, [round(b, 3) for b in winner.boundaries])
    return winner


# column splitting

def split_line_by_layout(line: list[dict], layout: TableLayout, page_width: int) -> dict[str, list[str]]:
    cols = layout.col_names
    out: dict[str, list[str]] = {c: [] for c in cols}
    for w in sorted(line, key=lambda x: float(x["left"])):
        txt = normalize_spaces(fix_ocr_word(str(w["text"])))
        if not txt:
            continue
        r = float(w["x_center"]) / max(page_width, 1)
        zone_idx = 0
        while zone_idx < len(layout.boundaries) and r > layout.boundaries[zone_idx]:
            zone_idx += 1
        out[cols[min(zone_idx, len(cols) - 1)]].append(txt)
    return out


def extract_line_columns(line: list[dict], layout: TableLayout, page_width: int) -> dict[str, str]:
    raw = split_line_by_layout(line, layout, page_width)
    parts: dict[str, str] = {}
    for col, words in raw.items():
        parts[col] = fix_ocr_artifacts(
            normalize_spaces(" ".join(merge_hyphenated_tokens(words)))
        )

    title_raw = parts.get("title", "")
    dates_col_text = normalize_ru_dates(_normalize_date_digits(parts.get("dates", "")))
    dates_raw = " ".join(DATE_RE.findall(dates_col_text))

    title_clean = normalize_spaces(fix_ocr_artifacts(title_raw))

    col_names = layout.col_names
    if "dates" in col_names:
        dates_boundary_idx = col_names.index("dates") - 1
        if 0 <= dates_boundary_idx < len(layout.boundaries):
            right_thresh = layout.boundaries[dates_boundary_idx] - 0.04
            right_words = [
                fix_ocr_word(str(w["text"]))
                for w in sorted(line, key=lambda x: float(x["left"]))
                if float(w["x_center"]) / max(page_width, 1) >= right_thresh
            ]
            right_text = normalize_ru_dates(_normalize_date_digits(
                fix_ocr_artifacts(normalize_spaces(" ".join(right_words)))
            ))
            right_dates = DATE_RE.findall(right_text)
            if right_dates:
                all_dates = sorted(
                    set(DATE_RE.findall(dates_raw) + right_dates),
                    key=lambda d: tuple(map(int, d.split(".")[::-1])),
                )
                dates_raw = " ".join(all_dates[:2])

    if not dates_raw:
        candidate = _normalize_date_digits(normalize_ru_dates(title_raw))
        found_dates = DATE_RE.findall(candidate)
        if found_dates:
            dates_raw = " ".join(found_dates)

    if not dates_raw:
        note_candidate = _normalize_date_digits(normalize_ru_dates(parts.get("note", "")))
        found_in_note = DATE_RE.findall(note_candidate)
        if found_in_note:
            dates_raw = " ".join(found_in_note)
            parts["note"] = normalize_spaces(DATE_RE.sub("", note_candidate))

    if dates_col_text:
        found = DATE_RE.findall(dates_col_text)
        if found:
            dates_raw = " ".join(found[:2])

    raw_note = parts.get("note", "")

    if _is_doc_range(raw_note):
        title_clean = smart_join_text(title_clean, raw_note)
        parts["note"] = ""
        raw_note = ""

    if not parts.get("sheets", "") and raw_note and re.fullmatch(r"[\s\d]+", raw_note):
        rescued_sheets = clean_sheets(raw_note)
        if rescued_sheets:
            parts["sheets"] = rescued_sheets
            parts["note"] = ""

    if not parts.get("sheets", ""):
        rightmost_words = [
            fix_ocr_word(str(w["text"]))
            for w in sorted(line, key=lambda x: float(x["left"]))
            if float(w["x_center"]) / max(page_width, 1) > 0.92
        ]
        if rightmost_words:
            positional_sheets = clean_sheets(" ".join(rightmost_words))
            if positional_sheets:
                parts["sheets"] = positional_sheets

    parts["title_clean"] = title_clean
    parts["dates_norm"] = dates_raw
    parts["sheets_norm"] = clean_sheets(parts.get("sheets", ""))
    parts["note_norm"] = clean_note(parts.get("note", ""))
    parts["case_index_norm"] = normalize_case_index(parts.get("case_index", ""))
    return parts


def finalize_row(row: RowRecord) -> dict:
    date_from, date_to = parse_dates(row.dates_raw, row.title)

    ci = normalize_case_index(row.case_index)
    title = normalize_inventory_title(clean_title_final(row.title))

    sheets = clean_sheets(row.sheets)
    note = clean_note(row.note)

    if not sheets and note and re.fullmatch(r"\d{1,4}", note):
        sheets = note
        note = ""

    return {
        "source_file": row.source_file, "page": row.page,
        "num": row.num,
        "case_index": ci if looks_like_case_index(ci) else "",
        "title": title,
        "date_from": date_from,
        "date_to": date_to,
        "sheets": sheets,
        "note": note,
    }


# debug helpers

def render_debug_layout_image(image_bgr, lines, layout, out_path, class_map=None):
    canvas = image_bgr.copy()
    h, w = canvas.shape[:2]
    COLORS = {"numbered_row_start": (0, 200, 0), "continuation": (0, 180, 255),
               "year_header": (255, 0, 255), "header": (0, 220, 220), "noise": (150, 150, 150)}
    for idx, line in enumerate(lines, 1):
        xs = [int(float(x["left"])) for x in line]
        ys = [int(float(x["top"])) for x in line]
        rs = [int(float(x["right"])) for x in line]
        bs = [int(float(x["bottom"])) for x in line]
        if not xs:
            continue
        lbl = (class_map or {}).get(idx, "")
        color = COLORS.get(lbl, (180, 180, 180))
        cv2.rectangle(canvas, (min(xs), min(ys)), (max(rs), max(bs)), color, 1)
        cv2.putText(canvas, str(idx), (min(xs), max(14, min(ys) - 3)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 0, 255), 1)
    if layout:
        for i, b in enumerate(layout.boundaries, 1):
            bx = int(b * w)
            for y in range(0, h, 10):
                cv2.line(canvas, (bx, y), (bx, min(h, y + 6)), (255, 80, 0), 1)
        cv2.putText(canvas, f"{layout.detection_method} c={layout.confidence:.2f}",
                    (4, h - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 200, 255), 1)
    cv2.imwrite(out_path, canvas)


def save_debug_excel(debug_dir, stem, page_num, suffix, rows):
    return


# per-line geometry helpers

def _line_y_bounds(line: list[dict]) -> tuple[float, float, float]:
    y_top = min(float(w["top"]) for w in line)
    y_bottom = max(float(w["bottom"]) for w in line)
    return y_top, (y_top + y_bottom) / 2.0, y_bottom


def _manual_is_year_header_or_fragment(line: list[dict], page_width: int) -> tuple[bool, str]:
    txt = normalize_spaces(line_to_text(line))
    if not txt or not line:
        return False, ""
    if DATE_RE.search(normalize_ru_dates(txt)):
        return False, ""
    clean = strip_noise_prefix(normalize_ocr_year_text(txt)).lower().strip()
    x_min = min(float(w["left"]) for w in line) / max(page_width, 1)
    x_max = max(float(w["right"]) for w in line) / max(page_width, 1)
    line_width = x_max - x_min
    centred = is_line_centered(line, page_width, tolerance=0.25)
    if not centred and x_min < 0.10:
        return False, ""
    year = should_be_year_line(txt)
    if year:
        if centred and line_width < 0.40 and len(txt) <= 20:
            return True, year
    if clean in {"год", "г", "г."} and line_width < 0.16 and x_min > 0.25:
        return True, ""
    return False, ""


def _manual_row_starts_from_first_column(
    words: pd.DataFrame,
    layout: TableLayout,
    page_width: int,
    last_num_int: Optional[int],
    median_line_height: float = 30.0,
    relaxed: bool = False,
) -> list[dict]:
    if words.empty or not layout.boundaries:
        return []
    first_b = float(layout.boundaries[0])
    first_col = words[
        (words["x_center"] / max(page_width, 1) < first_b)
        & (words["x_center"] / max(page_width, 1) > 0.005)
    ].copy()
    if first_col.empty:
        return []

    MIN_PX_PER_UNIT = max(10.0, median_line_height * 0.5)

    raw_starts: list[dict] = []
    local_last = last_num_int
    for ln in group_words_into_lines(first_col):
        txt = line_to_text(ln)
        if re.match(r"^\s*\d{1,2}\.\d{1,2}\.\d{4}", txt):
            continue
        if not re.match(r"^\s*\d{1,4}\.?\s*$", txt):
            continue
        num = _parse_row_num(txt)
        if num is None:
            continue
        if not relaxed and not is_plausible_next_num(num, local_last):
            continue
        if relaxed and (num <= 0 or (1900 <= num <= 2099)):
            continue
        y_top, y_center, y_bottom = _line_y_bounds(ln)
        raw_starts.append({"num": num, "y_top": y_top, "y_center": y_center,
                            "y_bottom": y_bottom, "first_col": txt})
        if not relaxed:
            local_last = num

    deduped: list[dict] = []
    for st in raw_starts:
        if deduped and abs(st["y_center"] - deduped[-1]["y_center"]) < 8:
            continue
        deduped.append(st)

    validated: list[dict] = []
    for st in deduped:
        if validated:
            prev = validated[-1]
            num_jump = abs(st["num"] - prev["num"]) if not relaxed else 1
            y_gap = st["y_top"] - prev["y_bottom"]
            min_expected_gap = max(1, num_jump) * MIN_PX_PER_UNIT
            if num_jump > 2 and y_gap < min_expected_gap:
                logger.debug(
                    "  Отклонён старт строки %d (прыжок=%d, gap=%.0fpx < min=%.0fpx)",
                    st["num"], num_jump, y_gap, min_expected_gap,
                )
                continue
        validated.append(st)

    return validated


def _append_parts_to_row(row: RowRecord, parts: dict[str, str]) -> None:
    title_part = parts.get("title_clean", "") or parts.get("title", "")
    dates_part = parts.get("dates_norm", "")
    sheets_part = parts.get("sheets_norm", "")
    note_part = parts.get("note_norm", "")
    ci_part = parts.get("case_index_norm", "")

    if not title_part and not dates_part and not sheets_part:
        return

    if title_part:
        row.title = smart_join_text(row.title, title_part)

    if dates_part:
        row.dates_raw = smart_join_text(row.dates_raw, dates_part)

    if sheets_part and not row.sheets:
        row.sheets = sheets_part

    if ci_part and not row.case_index and looks_like_case_index(ci_part):
        row.case_index = ci_part

    if note_part:
        if _is_doc_range(note_part):
            row.title = smart_join_text(row.title, note_part)
        elif not row.note:
            row.note = note_part

    row._line_count += 1


def _extract_inventory_rows_manual_strict(
    image_bgr: np.ndarray,
    source_file: str,
    page_num: int,
    words: pd.DataFrame,
    lines: list[list[dict]],
    layout: TableLayout,
    debug_dir: str,
    carry_year: str,
    pending_row: Optional[RowRecord],
    last_num_int: Optional[int],
    save_debug_images: bool = False,
) -> tuple[list[dict], str, Optional[RowRecord], Optional[TableLayout], Optional[int]]:
    page_h, page_w = image_bgr.shape[:2]
    stem = Path(source_file).stem

    line_heights = [
        max(float(w["bottom"]) for w in ln) - min(float(w["top"]) for w in ln)
        for ln in lines if ln
    ]
    median_line_height = float(np.median(line_heights)) if line_heights else 20.0
    bottom_cutoff = detect_bottom_cutoff(lines, page_h)

    year_marks: list[tuple[float, str]] = []
    for ln in lines:
        skip_year, year = _manual_is_year_header_or_fragment(ln, page_w)
        if skip_year and year:
            _, yc, _ = _line_y_bounds(ln)
            year_marks.append((yc, year))

    starts = _manual_row_starts_from_first_column(
        words, layout, page_w, last_num_int, median_line_height, relaxed=False
    )

    if not starts:
        starts = _manual_row_starts_from_first_column(
            words, layout, page_w, last_num_int, median_line_height, relaxed=True
        )
        if starts:
            logger.info("  Используем расслабленное определение старта строк (%d найдено)", len(starts))

    debug_rows: list[dict] = []
    class_map: dict[int, str] = {}

    if not starts:
        if pending_row is not None:
            for ln in lines:
                txt = normalize_spaces(line_to_text(ln))
                skip_year, _yr = _manual_is_year_header_or_fragment(ln, page_w)
                if skip_year or not txt or line_is_pure_noise(txt) or looks_like_header(txt):
                    continue
                y_top, _, _ = _line_y_bounds(ln)
                if y_top >= bottom_cutoff:
                    continue
                _append_parts_to_row(pending_row, extract_line_columns(ln, layout, page_w))
            save_debug_excel(debug_dir, stem, page_num, "manual_strict_rows", debug_rows)
            return [], carry_year, pending_row, layout, last_num_int
        return [], carry_year, pending_row, layout, last_num_int

    rows: list[RowRecord] = []
    current_year = carry_year

    if pending_row is not None:
        lead_bottom = max(0.0, starts[0]["y_top"] - median_line_height * 0.35)
        lead_words = words[(words["y_center"] >= 0.0) & (words["y_center"] < lead_bottom)].copy()
        for ln in (group_words_into_lines(lead_words) if not lead_words.empty else []):
            txt = normalize_spaces(line_to_text(ln))
            skip_year, _yr = _manual_is_year_header_or_fragment(ln, page_w)
            if txt and not skip_year and not line_is_pure_noise(txt) and not looks_like_header(txt):
                _append_parts_to_row(pending_row, extract_line_columns(ln, layout, page_w))
        rows.append(pending_row)
        pending_row = None

    current_row: Optional[RowRecord] = None

    for idx, st in enumerate(starts):
        if current_row is not None:
            rows.append(current_row)
            current_row = None

        for yc, yr in year_marks:
            if (idx == 0 and yc < st["y_center"]) or (
                    idx > 0 and starts[idx - 1]["y_center"] < yc < st["y_center"]):
                current_year = yr

        band_top = max(0.0, st["y_top"] - median_line_height * 0.35)
        if idx + 1 < len(starts):
            band_bottom = max(band_top + 1.0, starts[idx + 1]["y_top"] - median_line_height * 0.25)
        else:
            band_bottom = min(float(bottom_cutoff), float(page_h))

        band_words = words[(words["y_center"] >= band_top) & (words["y_center"] < band_bottom)].copy()
        band_lines = group_words_into_lines(band_words)

        current_row = RowRecord(source_file=source_file, page=page_num,
                                year_section=current_year, num=str(st["num"]),
                                _line_count=0)

        last_band_bottom = 0.0
        for ln in band_lines:
            txt = normalize_spaces(line_to_text(ln))
            y_top_ln, _, y_bot_ln = _line_y_bounds(ln)

            skip_year, yr = _manual_is_year_header_or_fragment(ln, page_w)
            if skip_year:
                gap_px = (y_top_ln - last_band_bottom) if last_band_bottom > 0 else float("inf")
                if gap_px <= 35:
                    skip_year = False
                    yr = ""

            if skip_year:
                if yr:
                    current_year = yr
                    current_row.year_section = yr
                last_band_bottom = y_bot_ln
                continue

            if not txt or line_is_pure_noise(txt) or looks_like_header(txt):
                continue

            if is_hard_table_footer(txt):
                break

            parts = extract_line_columns(ln, layout, page_w)
            _append_parts_to_row(current_row, parts)
            last_band_bottom = y_bot_ln
            debug_rows.append({
                "line_no": "manual_band",
                "raw_line": txt,
                "classification": "manual_row_band",
                "manual_row_num": st["num"],
                "band_top": round(band_top, 1),
                "band_bottom": round(band_bottom, 1),
                "first_col": st.get("first_col", ""),
                "title_clean": parts.get("title_clean", ""),
                "dates_norm": parts.get("dates_norm", ""),
                "sheets": parts.get("sheets_norm", ""),
                "note": parts.get("note_norm", ""),
            })

        last_num_int = int(st["num"])

    cleaned = [finalize_row(r) for r in rows if normalize_spaces(r.title) or normalize_spaces(r.dates_raw)]

    save_debug_excel(debug_dir, stem, page_num, "manual_strict_rows", debug_rows)
    if save_debug_images and debug_dir:
        pp = Path(debug_dir)
        pp.mkdir(parents=True, exist_ok=True)
        render_debug_layout_image(
            image_bgr, lines, layout,
            str(pp / f"{stem}_p{page_num}_manual_strict_layout_debug.png"),
            class_map,
        )

    return cleaned, current_year, current_row, layout, last_num_int


# MAIN PAGE EXTRACTOR

def extract_inventory_rows_from_page(
    image_bgr: np.ndarray,
    source_file: str,
    page_num: int,
    lang: str,
    debug_dir="debug",
    carry_year: str = "",
    pending_row: Optional[RowRecord] = None,
    previous_layout: Optional[TableLayout] = None,
    last_num_int: Optional[int] = None,
    save_debug_images: bool = False,
    layout_dir: str = "",
) -> tuple[list[dict], str, Optional[RowRecord], Optional[TableLayout], Optional[int]]:
    if layout_dir and _load_skip_ocr(source_file, page_num, layout_dir):
        logger.info("Пропуск OCR: %s, страница %s", source_file, page_num)
        return [], carry_year, pending_row, previous_layout, last_num_int
    saved_angle = _load_saved_angle(source_file, page_num, layout_dir) if layout_dir else 0.0
    if saved_angle:
        image_bgr = rotate_image_by_angle(image_bgr, saved_angle)

    words = ocr_words_multi(image_bgr, lang=lang)
    if words.empty:
        return [], carry_year, pending_row, previous_layout, last_num_int

    page_h, page_w = image_bgr.shape[:2]

    words = words[
        ~((words["x_center"] > page_w * 0.78) & (words["y_center"] < page_h * 0.22))
    ].copy()

    band_top, band_bottom = detect_table_band(words, page_h)
    words = words[(words["top"] >= band_top) & (words["bottom"] <= band_bottom)].copy()

    lines = group_words_into_lines(words)
    line_heights = [
        max(float(w["bottom"]) for w in ln) - min(float(w["top"]) for w in ln)
        for ln in lines if ln
    ]
    median_line_height = float(np.median(line_heights)) if line_heights else 20.0
    bottom_cutoff = detect_bottom_cutoff(lines, page_h)
    if bottom_cutoff < page_h:
        lines = [ln for ln in lines
                 if float(np.mean([float(x["y_center"]) for x in ln])) < bottom_cutoff]

    _saved = _load_saved_layout(source_file, page_num, layout_dir) if layout_dir else None
    if _saved is not None:
        layout = _saved
    else:
        layout = choose_layout(image_bgr, words, lines, page_w, previous_layout)

    stem = Path(source_file).stem
    save_debug_excel(debug_dir, stem, page_num, "ocr_lines", [
        {"line_no": i, "y_mean": float(np.mean([float(x["y_center"]) for x in ln])),
         "raw_line": normalize_spaces(line_to_text(ln))}
        for i, ln in enumerate(lines, 1)
    ])

    if layout.detection_method == "manual_editor":
        return _extract_inventory_rows_manual_strict(
            image_bgr=image_bgr, source_file=source_file, page_num=page_num,
            words=words, lines=lines, layout=layout, debug_dir=debug_dir,
            carry_year=carry_year, pending_row=pending_row,
            last_num_int=last_num_int, save_debug_images=save_debug_images,
        )

    rows: list[RowRecord] = []
    debug_rows: list[dict] = []
    class_map: dict[int, str] = {}
    current_year = carry_year
    current_row = pending_row
    last_row_bottom = 0.0
    start_idx = layout.header_line_idx + 1 if layout and layout.header_line_idx >= 0 else 0

    started_as_pending = pending_row is not None
    found_new_row_this_page = False
    last_content_text: str = ""

    for line_no, line in enumerate(lines, 1):
        whole_text = normalize_spaces(line_to_text(line))
        if not whole_text:
            continue

        y_top = float(min(float(x["top"]) for x in line))

        if is_hard_table_footer(whole_text) and y_top >= page_h * 0.65:
            class_map[line_no] = "noise"
            break

        if (line_no - 1) < start_idx and looks_like_header(whole_text):
            class_map[line_no] = "header"
            continue

        if line_is_pure_noise(whole_text):
            class_map[line_no] = "noise"
            continue

        parts = extract_line_columns(line, layout, page_w)
        first_col_text = _get_first_column_text(line, layout, page_w)
        row_num = _parse_row_num(first_col_text)

        year = should_be_year_line(whole_text)

        if year:
            x_min = min(float(w["left"]) for w in line) / max(page_w, 1)
            x_max = max(float(w["right"]) for w in line) / max(page_w, 1)
            line_width = x_max - x_min
            centred = is_line_centered(line, page_w, tolerance=0.25)
            prev_ends_with_connector = bool(_TRAILING_PREP_RE.search(last_content_text))

            max_year_gap_px = median_line_height * 0.8
            year_gap_px = (y_top - last_row_bottom) if last_row_bottom > 0 else float("inf")
            is_title_continuation = (current_row is not None and year_gap_px <= max_year_gap_px)

            is_standalone_year = (
                (line_width < 0.40 or centred)
                and len(whole_text) <= 20
                and row_num is None
                and not prev_ends_with_connector
                and not is_title_continuation
            )

            if is_standalone_year:
                if current_row is not None:
                    rows.append(current_row)
                    current_row = None
                current_year = year
                class_map[line_no] = "year_header"
                debug_rows.append({
                    "line_no": line_no, "raw_line": whole_text,
                    "classification": "year_header", "year": year,
                })
                logger.debug("  год -> %s (gap=%.0fpx)", current_year, year_gap_px)
                last_content_text = whole_text
                continue

        is_truncated_start = (
            row_num is not None
            and last_num_int is not None
            and not is_plausible_next_num(row_num, last_num_int)
            and _could_be_truncated_num(row_num, last_num_int)
            and last_row_bottom > 0
            and (y_top - last_row_bottom) > median_line_height * 1.2
        )

        if row_num is not None and (is_plausible_next_num(row_num, last_num_int) or is_truncated_start):
            if is_truncated_start:
                logger.info(
                    "  Принят усечённый номер строки %d (ожидалось после %d, gap=%.0fpx)",
                    row_num, last_num_int, y_top - last_row_bottom,
                )

            if last_num_int is not None and last_row_bottom > 0 and not is_truncated_start:
                num_jump = row_num - last_num_int
                y_gap = y_top - last_row_bottom
                min_expected = num_jump * max(10.0, median_line_height * 0.5)
                if num_jump > 2 and y_gap < min_expected:
                    logger.debug(
                        "  Отклонён ложный №%d (прыжок=%d, gap=%.0fpx < min=%.0fpx)",
                        row_num, num_jump, y_gap, min_expected,
                    )
                    if current_row is not None:
                        title_part = parts.get("title_clean", "") or parts.get("title", "")
                        if title_part:
                            current_row.title = smart_join_text(current_row.title, title_part)
                        dates_part = parts.get("dates_norm", "")
                        if dates_part:
                            current_row.dates_raw = smart_join_text(current_row.dates_raw, dates_part)
                        sheets_part = parts.get("sheets_norm", "")
                        if sheets_part and not current_row.sheets:
                            current_row.sheets = sheets_part
                        current_row._line_count += 1
                        last_row_bottom = max(float(w["bottom"]) for w in line)
                        class_map[line_no] = "continuation"
                    else:
                        class_map[line_no] = "noise"
                    last_content_text = whole_text
                    debug_rows.append({
                        "line_no": line_no, "raw_line": whole_text,
                        "classification": class_map.get(line_no, "?"),
                        "first_col": first_col_text, "row_num": row_num,
                        "title_clean": parts.get("title_clean", ""),
                        "dates_norm": parts.get("dates_norm", ""),
                        "sheets": parts.get("sheets_norm", ""),
                        "note": parts.get("note_norm", ""),
                    })
                    continue

            if current_row is not None:
                rows.append(current_row)

            title_val = parts.get("title_clean", "") or parts.get("title", "")
            dates_val = parts.get("dates_norm", "") or parts.get("dates", "")

            current_row = RowRecord(
                source_file=source_file, page=page_num, year_section=current_year,
                num=str(row_num),
                case_index=parts.get("case_index_norm", ""),
                title=title_val,
                dates_raw=dates_val,
                sheets=parts.get("sheets_norm", ""),
                note=parts.get("note_norm", ""),
                _line_count=1,
            )
            last_row_bottom = max(float(w["bottom"]) for w in line)
            last_num_int = row_num
            found_new_row_this_page = True
            class_map[line_no] = "numbered_row_start"

        elif current_row is not None:
            line_top = min(float(w["top"]) for w in line)
            line_gap = line_top - last_row_bottom

            allow_gap_break = not (started_as_pending and not found_new_row_this_page)

            gap_multiplier = 6.0 if current_row._line_count < 2 else 3.8
            if allow_gap_break and last_row_bottom > 0 and line_gap > median_line_height * gap_multiplier:
                rows.append(current_row)
                current_row = None
                class_map[line_no] = "noise"
                last_content_text = whole_text
                continue

            title_part = parts.get("title_clean", "") or parts.get("title", "")
            dates_part = parts.get("dates_norm", "")
            sheets_part = parts.get("sheets_norm", "")
            note_part = parts.get("note_norm", "")
            ci_part = parts.get("case_index_norm", "")

            if title_part:
                current_row.title = smart_join_text(current_row.title, title_part)
            if dates_part:
                current_row.dates_raw = smart_join_text(current_row.dates_raw, dates_part)
            if sheets_part and not current_row.sheets:
                current_row.sheets = sheets_part
            if ci_part and not current_row.case_index and looks_like_case_index(ci_part):
                current_row.case_index = ci_part
            if note_part:
                if _is_doc_range(note_part):
                    current_row.title = smart_join_text(current_row.title, note_part)
                elif not current_row.note:
                    current_row.note = note_part

            current_row._line_count += 1
            last_row_bottom = max(float(w["bottom"]) for w in line)
            class_map[line_no] = "continuation"

        else:
            class_map[line_no] = "noise"

        last_content_text = whole_text
        debug_rows.append({
            "line_no": line_no, "raw_line": whole_text,
            "classification": class_map.get(line_no, "?"),
            "first_col": first_col_text, "row_num": row_num,
            "title_clean": parts.get("title_clean", ""),
            "dates_norm": parts.get("dates_norm", ""),
            "sheets": parts.get("sheets_norm", ""),
            "note": parts.get("note_norm", ""),
        })

    cleaned = [finalize_row(r) for r in rows
               if normalize_spaces(r.title) or normalize_spaces(r.dates_raw)]

    save_debug_excel(debug_dir, stem, page_num, "filtered_rows", debug_rows)
    save_debug_excel(debug_dir, stem, page_num, "parsed_rows", cleaned)

    if save_debug_images and debug_dir:
        p = Path(debug_dir)
        p.mkdir(parents=True, exist_ok=True)
        render_debug_layout_image(image_bgr, lines, layout,
                                   str(p / f"{stem}_p{page_num}_layout_debug.png"),
                                   class_map)

    return cleaned, current_year, current_row, layout, last_num_int


# file collection + Excel export

def collect_files(paths: list[str]) -> list[str]:
    result: list[str] = []
    for p in paths:
        path = Path(p).expanduser().resolve()
        if path.is_dir():
            result.extend(str(f) for f in sorted(path.rglob("*"))
                          if f.is_file() and f.suffix.lower() in SUPPORTED_EXT)
        elif path.is_file():
            result.append(str(path))
        else:
            logger.warning("Не найдено: %s", p)
    return result


def _write_excel(df: pd.DataFrame, output_path: str, has_case_index: bool) -> None:
    from openpyxl.utils import get_column_letter
    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name="Опись", index=False)
        ws = writer.book["Опись"]
        if has_case_index:
            col_widths = [24, 8, 12, 72, 16, 16, 12, 32]
        else:
            col_widths = [24, 8, 72, 16, 16, 12, 32]
        for i, ww in enumerate(col_widths, 1):
            ws.column_dimensions[get_column_letter(i)].width = ww
        ws.freeze_panes = "A2"


def _unique_output_path(output_path: str) -> str:
    p = Path(output_path)
    if not p.exists():
        return str(p)
    i = 1
    while True:
        candidate = p.with_name(f"{p.stem} ({i}){p.suffix}")
        if not candidate.exists():
            return str(candidate)
        i += 1


def process_files_to_excel(
    file_paths: list[str],
    output_path: str,
    lang: str,
    debug_dir: str = "",
    save_debug_images: bool = False,
    layout_dir: str = "",
    only_page: int = 0,
) -> None:
    all_rows: list[dict] = []

    carry_year: str = ""
    pending_row: Optional[RowRecord] = None
    layout: Optional[TableLayout] = None
    last_num_int: Optional[int] = None
    any_has_case_index: bool = False

    for fp in file_paths:
        logger.info("Обработка: %s", fp)
        try:
            for image_bgr, label in load_pages(fp):
                page_num = 1
                m = re.search(r"[pf](\d+)$", label)
                if m:
                    page_num = int(m.group(1))

                if only_page and page_num != only_page:
                    continue

                rows, carry_year, pending_row, layout, last_num_int = \
                    extract_inventory_rows_from_page(
                        image_bgr=image_bgr, source_file=Path(fp).name,
                        page_num=page_num, lang=lang, debug_dir=debug_dir,
                        carry_year=carry_year, pending_row=pending_row,
                        previous_layout=layout, last_num_int=last_num_int,
                        save_debug_images=save_debug_images, layout_dir=layout_dir,
                    )
                if layout is not None and layout.ncols == 6:
                    any_has_case_index = True
                logger.info("  %s -> %d запис.", label, len(rows))
                all_rows.extend(rows)
        except Exception:
            logger.exception("Ошибка: %s", fp)

    if pending_row is not None and (
        normalize_spaces(pending_row.title) or normalize_spaces(pending_row.dates_raw)
    ):
        all_rows.append(finalize_row(pending_row))

    if not all_rows:
        logger.warning("Записи не найдены.")
        print("WARN:Записи не найдены.")
        return

    df = pd.DataFrame(all_rows)

    df = df.drop(columns=["page", "year_section"], errors="ignore")

    if any_has_case_index:
        ordered_cols = ["source_file", "num", "case_index", "title", "date_from", "date_to", "sheets", "note"]
    else:
        ordered_cols = ["source_file", "num", "title", "date_from", "date_to", "sheets", "note"]
        df = df.drop(columns=["case_index"], errors="ignore")

    keep = [c for c in ordered_cols if c in df.columns]
    df = df[keep].fillna("")

    df = df.drop_duplicates(
        subset=[c for c in ["source_file", "num", "case_index", "title", "date_from", "date_to"] if c in df.columns],
        keep="first",
    ).reset_index(drop=True)

    rename_map = {k: v for k, v in EXCEL_COLUMNS_RU.items() if k in df.columns}
    df = df.rename(columns=rename_map)

    saved_path = _unique_output_path(output_path)
    _write_excel(df, saved_path, has_case_index=any_has_case_index)

    logger.info("Сохранено -> %s  (%d записей)", saved_path, len(df))
    print(f"EXCEL_SAVED|{saved_path}|{len(df)}")


def main() -> None:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s | %(levelname)s | %(message)s")
    parser = argparse.ArgumentParser(description="Извлечение описи архива в Excel.")
    parser.add_argument("inputs", nargs="+", help="Файлы или папки")
    parser.add_argument("--out", default="inventory_columns.xlsx")
    parser.add_argument("--lang", default=DEFAULT_LANG)
    parser.add_argument("--debug-dir", default="")
    parser.add_argument("--layout-dir", default="")
    parser.add_argument("--debug-images", action="store_true")
    parser.add_argument("--only-page", type=int, default=0)
    args = parser.parse_args()
    files = collect_files(args.inputs)
    if not files:
        print("Файлы не найдены.", file=sys.stderr)
        sys.exit(1)
    process_files_to_excel(
        file_paths=files, output_path=args.out, lang=args.lang,
        debug_dir=args.debug_dir, save_debug_images=args.debug_images,
        layout_dir=args.layout_dir,
        only_page=args.only_page,
    )


if __name__ == "__main__":
    main()