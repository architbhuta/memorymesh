"""The naive baseline (PLAN.md §6.8): what a memory with no contradiction handling does.

An append-only list of raw sentences, each stored with its source name. A question retrieves the
top-k sentences by keyword overlap and the answer is those sentences, joined. It has no notion
of time, trust, supersession, dependencies or contexts, which is the point of the comparison.

Choices that keep the comparison fair to the baseline:
  * tokens are lowercased, stopwords dropped, possessives and a plural "s" stripped, so "runs"
    matches "run" and "prod-server-1's" matches "prod-server-1";
  * hostnames and versions stay whole ("3.1" never matches "3.10");
  * ties in overlap go to the newest sentence, the generous choice for a memory that cannot
    tell old from new;
  * sentences with no overlap are never returned, and every sentence carries its source name so
    provenance questions are a fair comparison.

This module imports nothing from `memorymesh`: it shares no normalization, temporal or scoring code
with the system it is compared against (a test enforces that).
"""
from __future__ import annotations

import re
from dataclasses import dataclass

STOPWORDS = frozenset("""a an the is are was were be been of in on at to for by with from and or it its
this that these those what which who whom whose when where how does do did has have had there any as
about tell me us""".split())
_TOKEN = re.compile(r"[a-z0-9]+(?:[-.][a-z0-9]+)*")
_VERSION = re.compile(r"\d+(?:\.\d+)+")


def _stem(token: str) -> str:
    if len(token) > 3 and token.isalpha() and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


def tokens(text: str) -> set[str]:
    text = re.sub(r"['’]s\b", "", text.lower())
    return {_stem(t) for t in _TOKEN.findall(text) if t not in STOPWORDS}


@dataclass(frozen=True)
class Entry:
    index: int
    text: str
    source: str
    observed_at: str | None = None


@dataclass(frozen=True)
class BaselineAnswer:
    answer: str                     # the retrieved sentences with their sources, joined (this is scored)
    entries: tuple[Entry, ...]      # what was retrieved, best first
    values: tuple[str, ...]         # the distinct version-like values found in them, best first


class NaiveMemory:
    def __init__(self, k: int = 3):
        self.k = self._check_k(k)
        self.entries: list[Entry] = []
        self._tokens: list[set[str]] = []

    @staticmethod
    def _check_k(k: int) -> int:
        if k < 1:
            raise ValueError(f"k must be at least 1, got {k}")
        return k

    @classmethod
    def from_records(cls, records, k: int = 3) -> "NaiveMemory":
        """Ingest data/demo_facts.json records in order: raw sentence, source name, date."""
        m = cls(k)
        for r in records:
            m.add(r["raw_text"], r["source"], r.get("observed_at"))
        return m

    def __len__(self) -> int:
        return len(self.entries)

    def add(self, text: str, source: str, observed_at: str | None = None) -> Entry:
        entry = Entry(len(self.entries), text, source, observed_at)
        self.entries.append(entry)
        self._tokens.append(tokens(text))
        return entry

    def retrieve(self, question: str, k: int | None = None) -> list[Entry]:
        k = self.k if k is None else self._check_k(k)
        q = tokens(question)
        scored = [(len(q & toks), e) for e, toks in zip(self.entries, self._tokens)]
        hits = [(s, e) for s, e in scored if s > 0]
        hits.sort(key=lambda se: (-se[0], -se[1].index))
        return [e for _, e in hits[:k]]

    def ask(self, question: str, k: int | None = None) -> BaselineAnswer:
        got = self.retrieve(question, k)
        values = tuple(dict.fromkeys(v for e in got for v in _VERSION.findall(e.text)))
        return BaselineAnswer("; ".join(f"{e.text} [{e.source}]" for e in got), tuple(got), values)
