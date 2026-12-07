"""Run MemoryMesh and the naive baseline on the same data and questions (PLAN.md §6.8).

Both systems ingest data/demo_facts.json in file order and answer data/demo_questions.json. One
scorer (memorymesh.scoring) grades MemoryMesh's short `answer` and the baseline's joined top-k
sentences. Used by scripts/compare_baseline.py, the golden test and the UI's compare tab.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from memorymesh import config, demo
from memorymesh.retrieval import ask
from memorymesh.scoring import score

from .naive_memory import NaiveMemory

QUESTIONS = config.DATA_DIR / "demo_questions.json"
CHECK_MIN = 11          # PLAN §12: MemoryMesh must score at least 11 of 12


@dataclass(frozen=True)
class Row:
    id: str
    question: str
    expected: list
    forbidden: list
    memorymesh: str
    memorymesh_correct: bool
    baseline: str
    baseline_correct: bool


@dataclass(frozen=True)
class Comparison:
    k: int
    rows: tuple[Row, ...]

    @property
    def total(self) -> int:
        return len(self.rows)

    @property
    def memorymesh_correct(self) -> int:
        return sum(r.memorymesh_correct for r in self.rows)

    @property
    def baseline_correct(self) -> int:
        return sum(r.baseline_correct for r in self.rows)


def load_questions(path: Path | str = QUESTIONS) -> dict:
    return json.loads(Path(path).read_text())


def run_comparison(k: int = 3, *, data: dict | None = None, questions: dict | None = None) -> Comparison:
    data = demo.load() if data is None else data
    questions = load_questions() if questions is None else questions
    now = questions["_meta"]["now"]
    baseline = NaiveMemory.from_records(data["records"], k)         # validates k
    store = demo.run(data).store
    rows = []
    for q in questions["questions"]:
        mm = ask(store, q["question"], now=now).answer
        base = baseline.ask(q["question"]).answer
        rows.append(Row(q["id"], q["question"], q["expected"], q["forbidden"],
                        mm, score(mm, q["expected"], q["forbidden"]).correct,
                        base, score(base, q["expected"], q["forbidden"]).correct))
    return Comparison(k, tuple(rows))


def sweep(ks: Iterable[int] = range(1, 6), **kw) -> dict[int, int]:
    """Baseline correct-answer count for each k: the result must not hinge on one tuned k."""
    return {k: run_comparison(k, **kw).baseline_correct for k in ks}


def _cut(text: str, width: int | None) -> str:
    text = " ".join(text.split())
    return text if width is None or len(text) <= width else text[:width - 1] + "…"


def format_table(c: Comparison, width: int = 34, full: bool = False) -> str:
    w = None if full else width
    mark = lambda ok: "✓" if ok else "✗"
    cells = [(r.id, _cut(r.question, w), f"{mark(r.memorymesh_correct)} {_cut(r.memorymesh, w)}",
              f"{mark(r.baseline_correct)} {_cut(r.baseline, w)}") for r in c.rows]
    head = ("id", "question", "MemoryMesh", "Baseline")
    widths = [max(len(row[i]) for row in [head, *cells]) for i in range(4)]
    line = lambda row: "  ".join(cell.ljust(wd) for cell, wd in zip(row, widths)).rstrip()
    pct = lambda n: f"{n}/{c.total} ({100 * n / c.total:.0f}%)"
    return "\n".join([line(head), line(tuple("-" * wd for wd in widths)), *map(line, cells), "",
                      f"{'MemoryMesh':<11} {pct(c.memorymesh_correct)}",
                      f"{'Baseline':<11} {pct(c.baseline_correct)}   (top-{c.k} keyword retrieval)"])
