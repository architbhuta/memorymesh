"""Side-by-side comparison of MemoryMesh and the naive baseline (PLAN.md §6.8, §12)."""
import copy
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

from baseline.compare import format_table, run_comparison, sweep

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def cmp():
    return run_comparison()


def test_rows_follow_the_question_file(cmp, demo_questions):
    assert [r.id for r in cmp.rows] == [q["id"] for q in demo_questions["questions"]]
    assert [r.question for r in cmp.rows] == [q["question"] for q in demo_questions["questions"]]
    assert cmp.total == 12 and cmp.k == 3


def test_memorymesh_answers_everything_and_the_baseline_does_not(cmp):
    assert cmp.memorymesh_correct == 12
    assert cmp.baseline_correct < cmp.memorymesh_correct


def test_the_result_does_not_depend_on_tuning_k():
    results = sweep(range(1, 18))          # from one sentence up to the whole 17-sentence memory
    assert set(results) == set(range(1, 18))
    assert max(results.values()) <= 4 < 12, results


def test_the_result_does_not_depend_on_the_tie_break_either(monkeypatch):
    """Ties in overlap go to the newest sentence. Going to the oldest instead must not change
    the verdict at any k: the baseline is weak by design, not by a tuned choice."""
    from baseline import compare, naive_memory

    class OldestFirst(naive_memory.NaiveMemory):
        def retrieve(self, question, k=None):
            k = self.k if k is None else self._check_k(k)
            q = naive_memory.tokens(question)
            hits = [(len(q & t), e) for e, t in zip(self.entries, self._tokens) if q & t]
            hits.sort(key=lambda se: (-se[0], se[1].index))
            return [e for _, e in hits[:k]]

    newest = sweep(range(1, 18))
    monkeypatch.setattr(compare, "NaiveMemory", OldestFirst)
    results = sweep(range(1, 18))
    assert results != newest                    # the other tie-break really ran
    assert max(results.values()) <= 4 < 12, results


def test_rows_carry_both_answers_and_their_verdicts(cmp):
    r = cmp.rows[0]
    assert r.memorymesh == "Python 3.12" and r.memorymesh_correct
    assert "[" in r.baseline and r.baseline_correct in (True, False)
    assert r.expected == ["3.12"] and "3.10" in r.forbidden


def test_both_systems_are_graded_by_the_same_scorer(demo_questions):
    q = copy.deepcopy(demo_questions)
    q["questions"][0]["expected"].append("nonsense-value")       # nobody can contain this
    row = run_comparison(questions=q).rows[0]
    assert not row.memorymesh_correct and not row.baseline_correct


def test_both_systems_are_fed_the_same_data(demo_facts):
    data = copy.deepcopy(demo_facts)
    data["records"] = [r for r in data["records"] if "3.12" not in r["raw_text"]]      # never learned 3.12
    q01 = next(r for r in run_comparison(data=data).rows if r.id == "q01")
    assert "3.12" not in q01.memorymesh and not q01.memorymesh_correct      # MemoryMesh never heard of it ...
    assert "3.12" not in q01.baseline and "migration-notice" not in q01.baseline   # ... and neither did the baseline


def test_comparison_is_deterministic():
    a, b = run_comparison(), run_comparison()
    assert a == b


def test_k_is_validated():
    with pytest.raises(ValueError):
        run_comparison(k=0)


def test_table_shows_every_question_and_the_totals(cmp):
    t = format_table(cmp)
    for r in cmp.rows:
        assert r.id in t
    assert re.search(r"MemoryMesh\s+12/12 \(100%\)", t)
    assert re.search(rf"Baseline\s+{cmp.baseline_correct}/12", t)
    assert "✓" in t and "✗" in t


def test_table_truncates_long_answers_unless_asked_not_to(cmp):
    short, full = format_table(cmp, width=20), format_table(cmp, full=True)
    assert "…" in short
    longest = max(len(r.baseline) for r in cmp.rows)
    assert all(len(line) < longest for line in short.splitlines())
    assert max(cmp.rows, key=lambda r: len(r.baseline)).baseline in full


# -- CLI ---------------------------------------------------------------------------

def run_cli(*args):
    return subprocess.run([sys.executable, "scripts/compare_baseline.py", *args],
                          cwd=ROOT, capture_output=True, text=True)


def test_cli_prints_the_comparison_and_passes_the_check(cmp):
    p = run_cli("--check", "--sweep")
    assert p.returncode == 0, p.stdout + p.stderr
    assert re.search(r"MemoryMesh\s+12/12", p.stdout) and "q12" in p.stdout
    assert "k=1" in p.stdout and "k=5" in p.stdout                # the sensitivity table
    assert "CHECK PASSED" in p.stdout


def test_cli_check_fails_when_memorymesh_drops_below_11_of_12(tmp_path, demo_questions):
    q = copy.deepcopy(demo_questions)
    for item in q["questions"][:2]:
        item["expected"].append("nonsense-value")
    f = tmp_path / "q.json"
    f.write_text(json.dumps(q))
    bad = run_cli("--check", "--questions", str(f))
    assert bad.returncode == 1 and "CHECK FAILED" in bad.stdout and "10/12" in bad.stdout
    assert run_cli("--questions", str(f)).returncode == 0         # without --check it only reports


def test_cli_rejects_a_nonsense_k():
    p = run_cli("--k", "0")
    assert p.returncode != 0 and "k must be" in p.stderr
