"""Golden test (PLAN.md §12): the full demo, ingested live, against the dataset's expectations."""
import re

import pytest

from baseline.compare import run_comparison
from memorymesh import demo


@pytest.fixture(scope="module")
def dr():
    return demo.run()


def test_every_decision_and_the_final_state_match_the_dataset(dr):
    assert [str(m) for m in demo.check(dr)] == []


def test_every_rule_fires_at_least_once(dr):
    fired = {re.match(r"R\d", d.rule).group() for d in dr.store.decisions()}
    assert fired == {f"R{i}" for i in range(1, 8)}


def test_the_demo_needs_no_llm(dr):
    assert not any(d.used_llm for d in dr.store.decisions())


def test_memorymesh_scores_at_least_11_of_12_and_beats_the_baseline():
    c = run_comparison()
    assert c.memorymesh_correct >= 11
    assert c.baseline_correct < c.memorymesh_correct


def test_memorymesh_gets_every_question_right_today():
    c = run_comparison()
    wrong = [r.id for r in c.rows if not r.memorymesh_correct]
    assert wrong == []


def test_the_storyline_failure_is_real():
    """PLAN §15: the naive memory answers 'what does prod run now?' with both 3.10 and 3.12."""
    q01 = next(r for r in run_comparison().rows if r.id == "q01")
    assert "3.10" in q01.baseline and "3.12" in q01.baseline and not q01.baseline_correct
