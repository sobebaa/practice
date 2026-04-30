"""
search/bm25_engine.py
======================
BM25-based search engine - faster and more precise than vector search for archival documents with distinctive vocabulary
- vector search finds "contextually similar" documents (good for discovery)
- BM25 finds documents that CONTAIN your query terms (good for locating)
- gor archival work: "find all documents mentioning "Surname" -> BM25 wins
- gor archival work: "find documents about tax reform" -> vectors win
- BM25 is 100-1000x faster than cosine similarity on large collections
- BM25 requires zero GPU, no model loading, works instantly

pip install rank_bm25 !!!!!!!!!!!!!!!!!!!!!!!!!!!
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from domain.schemas import OCRBlock, OCRDocument

logger = logging.getLogger(__name__)

_TOKEN_RE    = re.compile(r"[A-Za-zА-Яа-яӘәҒғҚқҢңӨөҰұҮүҺһІіЁёѢѣѲѳѴѵ0-9]+")
_KAZAKH_CHARS = set("ӘәҒғҚқҢңӨөҰұҮүҺһІі")
_CYR_RE      = re.compile(r"[А-Яа-яЁё]")
_OLD_RU_MAP  = {"ѣ": "е", "і": "и", "ѳ": "ф", "ѵ": "и", "ъ": ""}

_KZ_SUFFIXES = sorted([
    "дың","дің","ның","нің","тың","тің",
    "ларға","лерге","дарға","дерге","тарға","терге",
    "лардан","лерден","дардан","дерден","тардан","терден",
    "ларды","лерді","дарды","дерді","тарды","терді",
    "лар","лер","дар","дер","тар","тер",
    "ға","ге","қа","ке","да","де","та","те",
    "дан","ден","нан","нен","тан","тен",
    "ды","ді","ны","ні","ты","ті",
    "ың","ің","ыңыз","іңіз","ымыз","іміз",
    "ым","ім","ы","і","м",
    "ған","ген","қан","кен","атын","етін","йтын","йтін","у",
], key=len, reverse=True)


def _strip_kz(word: str) -> str:
    w = word.lower()
    changed = True
    while changed:
        changed = False
        for suf in _KZ_SUFFIXES:
            if w.endswith(suf) and len(w) - len(suf) >= 3:
                w = w[: len(w) - len(suf)]
                changed = True
                break
    return w


def _normalize_word(word: str) -> str:
    w = word.lower()
    # Old Russian -> modern
    w = "".join(_OLD_RU_MAP.get(ch, ch) for ch in w)
    # Kazakh suffix stripping
    if any(ch in _KAZAKH_CHARS for ch in w):
        return _strip_kz(w)
    # Russian lemmatisation
    if _CYR_RE.search(w):
        return _ru_lemma(w)
    # English stemming
    if w.isascii():
        return _en_stem(w)
    return w


_morph = None
_morph_tried = False

def _ru_lemma(word: str) -> str:
    global _morph, _morph_tried
    if not _morph_tried:
        _morph_tried = True
        try:
            import pymorphy3
            _morph = pymorphy3.MorphAnalyzer()
        except ImportError:
            pass
    if _morph is None:
        return word
    parsed = _morph.parse(word)
    return parsed[0].normal_form if parsed else word


_stemmer = None
_stemmer_tried = False

def _en_stem(word: str) -> str:
    global _stemmer, _stemmer_tried
    if not _stemmer_tried:
        _stemmer_tried = True
        try:
            from nltk.stem import SnowballStemmer
            _stemmer = SnowballStemmer("english")
        except ImportError:
            pass
    if _stemmer is None:
        return word
    return _stemmer.stem(word)


def _tokenize(text: str) -> list[str]:
    return [_normalize_word(w) for w in _TOKEN_RE.findall(text) if len(w) >= 2]


# BM25 index entry

@dataclass
class BM25Entry:
    doc_path:   str
    title:      str
    page:       int
    block_idx:  int
    text:       str
    confidence: float
    engine:     str
    rescue_used: bool = False


@dataclass
class BM25Hit:
    entry:   BM25Entry
    score:   float
    snippet: str = ""

    @property
    def source_path(self) -> str:  return self.entry.doc_path
    @property
    def title(self) -> str:        return self.entry.title
    @property
    def page(self) -> int:         return self.entry.page
    @property
    def confidence(self) -> float: return self.entry.confidence
    @property
    def engine(self) -> str:       return self.entry.engine
    @property
    def rescue_used(self) -> bool: return self.entry.rescue_used
    @property
    def match_type(self) -> str:   return "keyword"


class BM25Index:
    INDEX_FILE = ".ocr_bm25.json"

    def __init__(self):
        self._entries:   list[BM25Entry]  = []
        self._corpus:    list[list[str]]  = []
        self._bm25 = None

    def add_document(self, doc: OCRDocument) -> None:
        for b in (doc.blocks or []):
            text = (b.text or "").strip()
            if not text:
                continue
            tokens = _tokenize(text)
            if not tokens:
                continue
            entry = BM25Entry(
                doc_path    = doc.source_path or "",
                title       = doc.title or Path(doc.source_path or "").name,
                page        = b.page,
                block_idx   = b.reading_order,
                text        = text,
                confidence  = b.confidence,
                engine      = b.engine,
                rescue_used = getattr(doc, "rescue_used", False),
            )
            self._entries.append(entry)
            self._corpus.append(tokens)

    def build(self) -> None:
        if not self._corpus:
            return
        try:
            from rank_bm25 import BM25Okapi
            self._bm25 = BM25Okapi(self._corpus)
            logger.info("BM25 index built: %d blocks", len(self._corpus))
        except ImportError:
            logger.warning(
                "rank_bm25 not installed — using fallback TF search. "
                "Install with: pip install rank_bm25"
            )
            self._bm25 = None

    def search(
        self,
        query: str,
        top_k: int = 20,
        page: Optional[int] = None,
    ) -> list[BM25Hit]:
        query_tokens = _tokenize(query)
        if not query_tokens or not self._entries:
            return []

        if self._bm25 is not None:
            scores = self._bm25.get_scores(query_tokens)
        else:
            scores = self._tf_scores(query_tokens)

        # Filter by page if requested
        pairs = [
            (float(scores[i]), i)
            for i in range(len(scores))
            if page is None or self._entries[i].page == page
        ]
        pairs.sort(key=lambda x: -x[0])

        hits = []
        for score, idx in pairs[:top_k]:
            if score < 0.01:
                break
            entry   = self._entries[idx]
            snippet = self._make_snippet(entry.text, query_tokens)
            hits.append(BM25Hit(entry=entry, score=score, snippet=snippet))
        return hits

    def save(self, folder: str) -> None:
        out = Path(folder) / self.INDEX_FILE
        data = {
            "entries": [
                {
                    "doc_path":    e.doc_path,
                    "title":       e.title,
                    "page":        e.page,
                    "block_idx":   e.block_idx,
                    "text":        e.text,
                    "confidence":  e.confidence,
                    "engine":      e.engine,
                    "rescue_used": e.rescue_used,
                }
                for e in self._entries
            ],
            "corpus": self._corpus,
        }
        import json
        out.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        logger.info("BM25 index saved: %d entries → %s", len(self._entries), out)

    def load(self, folder: str) -> bool:
        src = Path(folder) / self.INDEX_FILE
        if not src.exists():
            return False
        import json
        try:
            data = json.loads(src.read_text(encoding="utf-8"))
            self._entries = [BM25Entry(**e) for e in data["entries"]]
            self._corpus  = data["corpus"]
            self.build()
            logger.info("BM25 index loaded: %d entries", len(self._entries))
            return True
        except Exception as e:
            logger.warning("BM25 load failed: %s", e)
            return False

    # fallback TF scorer (no rank_bm25)

    def _tf_scores(self, query_tokens: list[str]) -> list[float]:
        scores = []
        qset   = set(query_tokens)
        for doc_tokens in self._corpus:
            doc_set = set(doc_tokens)
            score   = len(qset & doc_set) / max(len(qset), 1)
            scores.append(score)
        return scores

    # snippet generation

    @staticmethod
    def _make_snippet(text: str, query_tokens: list[str], window: int = 200) -> str:
        norm_text = text.lower()
        best_pos  = len(text)
        for tok in query_tokens:
            p = norm_text.find(tok)
            if p != -1 and p < best_pos:
                best_pos = p
        start = max(0, best_pos - window // 2)
        end   = min(len(text), start + window)
        snip  = text[start:end].strip()
        if start > 0: snip = "…" + snip
        if end < len(text): snip = snip + "…"
        # Highlight matched tokens
        for tok in query_tokens:
            import re as _re
            snip = _re.sub(
                rf"({_re.escape(tok)})",
                r"[[\1]]",
                snip,
                flags=_re.IGNORECASE,
            )
        return snip
