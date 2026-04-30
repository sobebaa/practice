"""
search/engine.py
================
multilingual OCR search engine. moved from nlp/search.py - logic unchanged, imports updated
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

from domain.schemas import OCRBlock, OCRDocument

_TOKEN_RE = re.compile(r"[A-Za-zА-Яа-яӘәҒғҚқҢңӨөҰұҮүҺһІіЁё0-9]+")
_KAZAKH_CHARS = set("ӘәҒғҚқҢңӨөҰұҮүҺһІі")
_CYR_RE = re.compile(r"[А-Яа-яЁё]")

_OLD_RU_MAP: dict[str, str] = {
    "ѣ": "е",
    "і": "и",
    "ѳ": "ф",
    "ѵ": "и",
    "ъ": "",
}

_KZ_SUFFIXES: List[str] = sorted(
    [
        "дың", "дің", "ның", "нің", "тың", "тің",
        "ларға", "лерге", "дарға", "дерге", "тарға", "терге",
        "лардан", "лерден", "дардан", "дерден", "тардан", "терден",
        "ларды", "лерді", "дарды", "дерді", "тарды", "терді",
        "лар", "лер", "дар", "дер", "тар", "тер",
        "ға", "ге", "қа", "ке", "да", "де", "та", "те",
        "дан", "ден", "нан", "нен", "тан", "тен",
        "ды", "ді", "ны", "ні", "ты", "ті",
        "ың", "ің", "ыңыз", "іңіз", "ымыз", "іміз",
        "ым", "ім", "ы", "і", "м",
        "ған", "ген", "қан", "кен",
        "атын", "етін", "йтын", "йтін",
        "у",
    ],
    key=len,
    reverse=True,
)


def _strip_kazakh_suffixes(word: str) -> str:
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


def _is_kazakh_word(word: str) -> bool:
    return any(ch in _KAZAKH_CHARS for ch in word)


def _normalize_old_ru(word: str) -> str:
    result = []
    for ch in word.lower():
        result.append(_OLD_RU_MAP.get(ch, ch))
    return "".join(result)


def _merge_spans(spans: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
    if not spans:
        return []
    spans = sorted(spans)
    merged = [spans[0]]
    for start, end in spans[1:]:
        last_start, last_end = merged[-1]
        if start <= last_end:
            merged[-1] = (last_start, max(last_end, end))
        else:
            merged.append((start, end))
    return merged


class MorphNormaliser:
    def __init__(self) -> None:
        self._morph = None
        self._en_stemmer = None
        self._morph_tried = False
        self._stem_tried = False

    def normalise(self, word: str) -> str:
        word = word.lower().strip()
        if not word:
            return word
        if _is_kazakh_word(word):
            return _strip_kazakh_suffixes(word)
        if _CYR_RE.search(word):
            norm = _normalize_old_ru(word)
            return self._ru_lemma(norm)
        if word.isascii():
            return self._en_stem(word)
        return word

    def _ru_lemma(self, word: str) -> str:
        if not self._morph_tried:
            self._morph_tried = True
            try:
                import pymorphy3
                self._morph = pymorphy3.MorphAnalyzer()
            except ImportError:
                pass

        if self._morph is None:
            return word
        parsed = self._morph.parse(word)
        return parsed[0].normal_form if parsed else word

    def _en_stem(self, word: str) -> str:
        if not self._stem_tried:
            self._stem_tried = True
            try:
                from nltk.stem import SnowballStemmer
                self._en_stemmer = SnowballStemmer("english")
            except ImportError:
                pass
        if self._en_stemmer is None:
            return word
        return self._en_stemmer.stem(word)


@dataclass
class SearchMatch:
    block: OCRBlock
    positions: List[Tuple[int, int]]
    score: float
    snippet: str
    doc_url: Optional[str] = None

    def highlighted_text(self) -> str:
        text = self.block.text
        result = []
        prev = 0
        for start, end in _merge_spans(self.positions):
            result.append(text[prev:start])
            result.append("[[" + text[start:end] + "]]")
            prev = end
        result.append(text[prev:])
        return "".join(result)


class OCRSearchEngine:
    def __init__(self, mode: str = "morph"):
        self.mode = mode
        self._normaliser = MorphNormaliser() if mode == "morph" else None

    def _norm(self, word: str) -> str:
        if self._normaliser:
            return self._normaliser.normalise(word)
        return word.lower()

    def search(
        self,
        blocks: List[OCRBlock],
        query: str,
        page: Optional[int] = None,
    ) -> List[SearchMatch]:
        query = query.strip()
        if not query or not blocks:
            return []

        query_terms = _TOKEN_RE.findall(query)
        if not query_terms:
            return []

        norm_terms = [self._norm(t) for t in query_terms]

        matches: List[SearchMatch] = []
        for block in blocks:
            if page is not None and block.page != page:
                continue
            if not (block.text or "").strip():
                continue

            text = block.text
            tokens = _TOKEN_RE.finditer(text)

            token_list = [(m.start(), m.end(), m.group()) for m in tokens]
            norm_tokens = [(s, e, self._norm(w)) for s, e, w in token_list]

            positions = self._find_term_positions(norm_terms, norm_tokens, text)
            if positions:
                score = self._score(len(query_terms), block, positions, text)
                snippet = self._make_snippet(text, positions)
                matches.append(SearchMatch(
                    block=block,
                    positions=positions,
                    score=score,
                    snippet=snippet,
                ))

        matches.sort(key=lambda m: m.score, reverse=True)
        return matches

    def search_text(
        self,
        blocks: List[OCRBlock],
        query: str,
        page: Optional[int] = None,
    ) -> List[str]:
        return [m.block.text for m in self.search(blocks, query, page=page)]

    def search_document(
        self,
        document: OCRDocument,
        query: str,
        page: Optional[int] = None,
        max_results: int = 20,
    ) -> List[SearchMatch]:
        matches = self.search(document.blocks, query, page=page)
        for m in matches:
            m.doc_url = self._build_document_url(document, m.block.page)
        return matches[:max_results]

    def _find_term_positions(
        self,
        norm_terms: List[str],
        norm_tokens: List[Tuple[int, int, str]],
        text: str,
    ) -> List[Tuple[int, int]]:
        positions: List[Tuple[int, int]] = []
        n_tokens = len(norm_tokens)

        for i in range(n_tokens):
            s0, e0, t0 = norm_tokens[i]
            if not norm_terms or t0 != norm_terms[0]:
                continue

            if len(norm_terms) == 1:
                positions.append((s0, e0))
                continue

            if i + len(norm_terms) - 1 >= n_tokens:
                continue

            all_match = all(
                norm_tokens[i + j][2] == norm_terms[j]
                for j in range(1, len(norm_terms))
            )
            if all_match:
                last_end = norm_tokens[i + len(norm_terms) - 1][1]
                positions.append((s0, last_end))

        # ищем в нормализованном токенизированном тексте и потом мапим к диапазону токенов
        if not positions and norm_tokens and norm_terms:
            raw_query = " ".join(norm_terms)
            joined_terms = [t for _, _, t in norm_tokens]
            norm_text = " ".join(joined_terms)

            idx = norm_text.find(raw_query)
            if idx != -1:
                tokens_before = norm_text[:idx].count(" ")
                if tokens_before < len(norm_tokens):
                    start_token_idx = tokens_before
                    end_token_idx = min(
                        start_token_idx + len(norm_terms) - 1,
                        len(norm_tokens) - 1,
                    )
                    char_start = norm_tokens[start_token_idx][0]
                    char_end = norm_tokens[end_token_idx][1]
                    if char_end > char_start:
                        positions.append((char_start, char_end))

        return _merge_spans(positions)

    def _score(
        self,
        query_terms_count: int,
        block: OCRBlock,
        positions: List[Tuple[int, int]],
        text: str,
    ) -> float:
        density = sum(e - s for s, e in positions) / max(len(text), 1)
        return (
            query_terms_count * 20.0
            + block.confidence * 25.0
            + density * 15.0
            + max(0.0, 5.0 - min(block.reading_order, 50) * 0.05)
        )

    def _make_snippet(
        self,
        text: str,
        positions: List[Tuple[int, int]],
        window: int = 220,
    ) -> str:
        if not text:
            return ""
        spans = _merge_spans(positions)
        if not spans:
            snippet = " ".join(text.split())
            return snippet[:window] + ("..." if len(snippet) > window else "")

        first_start, first_end = spans[0]
        left = max(0, first_start - window // 2)
        right = min(len(text), first_end + window // 2)

        while left > 0 and text[left] not in {" ", "\n", "\t"}:
            left -= 1
        while right < len(text) and text[right - 1] not in {" ", "\n", "\t"}:
            right += 1
            if right >= len(text):
                right = len(text)
                break

        local_spans = []
        for start, end in spans:
            if end <= left or start >= right:
                continue
            local_spans.append((max(start, left) - left, min(end, right) - left))

        snippet_text = text[left:right]
        local_spans = _merge_spans(local_spans)

        result = []
        prev = 0
        for start, end in local_spans:
            result.append(snippet_text[prev:start])
            result.append("[[" + snippet_text[start:end] + "]]")
            prev = end
        result.append(snippet_text[prev:])

        snippet = "".join(result).replace("\n", " ").strip()
        if left > 0:
            snippet = "..." + snippet
        if right < len(text):
            snippet = snippet + "..."
        return " ".join(snippet.split())

    @staticmethod
    def _build_document_url(doc: OCRDocument, page: int) -> Optional[str]:
        base = doc.source_url
        if not base:
            try:
                base = Path(doc.source_path).resolve().as_uri()
            except Exception:
                return None
        if (doc.source_path or "").lower().endswith(".pdf"):
            return f"{base}#page={page}"
        return base