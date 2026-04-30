"""
search/normalizers/kazakh.py
==============================
kazakh suffix stripping for morphological search. pure rule-based, no external libraries
"""

from __future__ import annotations

_KAZAKH_CHARS = set("ӘәҒғҚқҢңӨөҰұҮүҺһІі")

_SUFFIXES: list[str] = sorted(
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


def is_kazakh(word: str) -> bool:
    return any(ch in _KAZAKH_CHARS for ch in word)


def normalize(word: str) -> str:
    w = word.lower()
    changed = True
    while changed:
        changed = False
        for suf in _SUFFIXES:
            if w.endswith(suf) and len(w) - len(suf) >= 3:
                w = w[: len(w) - len(suf)]
                changed = True
                break
    return w
