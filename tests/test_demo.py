"""The scripted demo against data/demo_facts.json (the 5:45 checkpoint), and the checker itself."""
import copy
import subprocess
import sys
from pathlib import Path

import pytest

from memorymesh import demo

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def result():
    dr = demo.run()
    return dr, demo.check(dr)


def test_every_record_is_decided(result):
    dr, _ = result
    assert [rec["id"] for rec, _ in dr.steps] == [r["id"] for r in dr.data["records"]]
    assert dr.pending == [] and dr.step() is None


def test_demo_matches_spec_except_dependency_checks(result):
    _, mismatches = result
    core = [str(m) for m in mismatches if m.category != demo.DEPS]
    assert core == []


@pytest.mark.xfail(strict=True, reason="stale propagation and dependency capture land with deps.py; "
                                        "remove this marker then")
def test_demo_matches_spec_fully(result):
    _, mismatches = result
    assert [str(m) for m in mismatches] == []


def test_no_llm_used_in_scripted_demo(result):
    dr, _ = result
    assert not any(o.used_llm for _, o in dr.steps)
    assert [d.rule for d in dr.store.decisions()] == [r["expected"]["rule"] for r in dr.data["records"]]


def tampered(edit):
    data = copy.deepcopy(demo.load())
    edit(data)
    return demo.check(demo.run(data))


def where_what(ms):
    return {(m.where, m.what) for m in ms if m.category != demo.DEPS}


@pytest.mark.parametrize("edit,expected", [
    (lambda d: d["records"][8]["expected"].update(rule="R4-superset"), ("r09", "rule")),
    (lambda d: d["records"][8]["expected"].update(action="MODIFY"), ("r09", "action")),
    (lambda d: d["records"][12]["expected"].update(new_fact_status="ACTIVE"), ("r13", "new fact status")),
    (lambda d: d["records"][12]["expected"].pop("truncates"), ("r13", "truncates")),
    (lambda d: d["records"][14]["expected"].update(contradicts="r01"), ("r15", "contradicts")),
    (lambda d: d["final_state"]["r09"].update(confidence=0.99), ("final r09", "confidence")),
    (lambda d: d["final_state"]["r01"].update(valid_to="2026-03-01"), ("final r01", "valid_to")),
    (lambda d: d["final_state"]["r06"]["sources"].append("eng-wiki"), ("final r06", "sources")),
    (lambda d: d["final_state"]["r15"].update(status="ACTIVE"), ("final r15", "status")),
    (lambda d: d["final_links"].pop(), ("links", "unexpected")),
    (lambda d: d["final_state"].pop("r17"), ("facts", "fact set")),
])
def test_checker_reports_spec_differences(edit, expected):
    assert expected in where_what(tampered(edit))


def test_checker_flags_deps_category():
    ms = tampered(lambda d: d["records"][8]["expected"].update(stale=["r03", "r04"]))
    assert ("r09", "stale", demo.DEPS) in {(m.where, m.what, m.category) for m in ms}


def test_step_through_matches_full_run(result):
    full, _ = result
    dr = demo.start()
    for _ in range(9):
        dr.step()
    assert [r["id"] for r in dr.pending][:1] == ["r10"]
    dr.run_all()
    assert [(o.action, o.rule) for _, o in dr.steps] == [(o.action, o.rule) for _, o in full.steps]


def test_cli_check_exit_code_reflects_mismatches(result, tmp_path):
    _, mismatches = result
    db = tmp_path / "demo.db"
    for _ in range(2):      # a second run on the same file resets it first
        p = subprocess.run([sys.executable, "scripts/run_demo.py", "--check", "--quiet", "--db", str(db)],
                           cwd=ROOT, capture_output=True, text=True)
        assert p.returncode == (1 if mismatches else 0), p.stderr
        assert "r17 2026-05-10 REPLACE" in p.stdout
        assert ("CHECK FAILED" if mismatches else "CHECK PASSED") in p.stdout
