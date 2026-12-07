"""The question scorer (PLAN.md §6.8). One scorer grades MemoryMesh and the naive baseline.

An answer is correct when its text contains every `expected` string and no `forbidden` string.
Matching is case-insensitive and on token boundaries: no word character on either side, and no
".digit" continuation, so "3.1" never matches "3.10" and "3.12" never matches "3.12.0".
This is the same matcher tests/test_dataset.py uses on the dataset's oracle.
"""
from __future__ import annotations

import re
from dataclasses import dataclass


def contains(text: str, needle: str) -> bool:
    return re.search(rf"(?<!\w)(?<!\d\.){re.escape(needle.lower())}(?!\w|\.\d)", text.lower()) is not None


@dataclass(frozen=True)
class Score:
    missing: tuple[str, ...]            # expected strings the answer does not contain
    forbidden_found: tuple[str, ...]    # forbidden strings the answer does contain

    @property
    def correct(self) -> bool:
        return not self.missing and not self.forbidden_found


def score(text: str, expected, forbidden) -> Score:
    return Score(tuple(e for e in expected if not contains(text, e)),
                 tuple(f for f in forbidden if contains(text, f)))
