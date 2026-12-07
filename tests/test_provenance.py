"""Noisy-OR confidence and the source read helpers (PLAN.md §6.5)."""
import math

import pytest

from memorymesh import provenance
from memorymesh.engine import Claim, Engine, Hooks
from memorymesh.store import Store

PY = ("prod-server-1", "python_version", "global")


@pytest.fixture
def store():
    s = Store()
    for name, kind, trust in [("migration-notice", "document", 0.9), ("ops-runbook", "document", 0.9),
                              ("monitoring-agent", "sensor", 0.85), ("slack-random", "chat", 0.4)]:
        s.add_source(name, kind, trust)
    return s


def new_fact(store):
    return store.add_fact(subject=PY[0], attribute=PY[1], context=PY[2], value="Python 3.12",
                          value_norm="3.12", valid_from="2026-03-01", confidence=0.0,
                          observed_at="2026-03-01")


def attach(store, fid, name, date="2026-03-01", wording=None):
    return store.attach_source(fid, store.get_source(name).id, date, wording or f"{name} says 3.12")


# -- noisy-OR ----------------------------------------------------------------------

@pytest.mark.parametrize("trusts,expected", [
    ([0.9], 0.9),
    ([0.9, 0.9], 0.99),                 # the demo's r09 + ops-runbook
    ([0.9, 0.85], 0.985),
    ([0.9, 0.9, 0.85], 0.9985),
    ([0.4, 0.85], 0.91),
    ([1.0, 0.3], 1.0),
    ([0.0, 0.0], 0.0),
])
def test_noisy_or_values(trusts, expected):
    assert provenance.noisy_or(trusts) == pytest.approx(expected, abs=1e-12)


def test_noisy_or_of_nothing_is_zero():
    assert provenance.noisy_or([]) == 0.0


def test_noisy_or_ignores_order_and_never_exceeds_one():
    a = provenance.noisy_or([0.9, 0.4, 0.85])
    assert a == pytest.approx(provenance.noisy_or([0.85, 0.9, 0.4]), abs=1e-12)
    assert 0.0 <= provenance.noisy_or([0.99] * 50) <= 1.0


def test_noisy_or_adding_a_source_never_lowers_confidence():
    base = provenance.noisy_or([0.9])
    for extra in (0.0, 0.1, 0.4, 0.9):
        assert provenance.noisy_or([0.9, extra]) >= base


@pytest.mark.parametrize("bad", [[1.2], [-0.1], [0.5, 2]])
def test_noisy_or_rejects_trust_outside_0_1(bad):
    with pytest.raises(ValueError):
        provenance.noisy_or(bad)


# -- confidence from the store -------------------------------------------------------

def test_confidence_combines_the_attached_sources(store):
    fid = new_fact(store)
    assert provenance.confidence(store, fid) == 0.0          # nothing attached yet
    attach(store, fid, "migration-notice")
    assert provenance.confidence(store, fid) == pytest.approx(0.9)
    attach(store, fid, "ops-runbook")
    attach(store, fid, "monitoring-agent")
    assert provenance.confidence(store, fid) == pytest.approx(0.9985)


def test_the_same_source_repeating_itself_does_not_raise_confidence(store):
    fid = new_fact(store)
    attach(store, fid, "ops-runbook")
    before = provenance.confidence(store, fid)
    assert attach(store, fid, "ops-runbook", date="2026-03-09") is False
    assert provenance.confidence(store, fid) == before == pytest.approx(0.9)


def test_two_different_sources_with_equal_trust_both_count(store):
    fid = new_fact(store)
    attach(store, fid, "migration-notice")
    attach(store, fid, "ops-runbook")
    assert provenance.confidence(store, fid) == pytest.approx(0.99)


def test_engine_default_hooks_use_provenance(store):
    fid = new_fact(store)
    attach(store, fid, "migration-notice")
    attach(store, fid, "monitoring-agent")
    assert Hooks().confidence(store, fid) == provenance.confidence(store, fid)


# -- read helpers ---------------------------------------------------------------------

def test_sources_lists_trust_and_wording_original_first(store):
    fid = new_fact(store)
    attach(store, fid, "ops-runbook", "2026-03-02", "Runbook: prod-server-1 runs 3.12.")
    attach(store, fid, "migration-notice", "2026-03-01", "prod-server-1 was migrated to Python 3.12 today.")
    got = provenance.sources(store, fid)
    assert [(s.source_name, s.trust, s.raw_text) for s in got] == [
        ("migration-notice", 0.9, "prod-server-1 was migrated to Python 3.12 today."),
        ("ops-runbook", 0.9, "Runbook: prod-server-1 runs 3.12.")]


def test_sources_of_a_fact_without_sources_is_empty(store):
    assert provenance.sources(store, new_fact(store)) == []


def test_corroboration_count_is_the_sources_beyond_the_first(store):
    fid = new_fact(store)
    assert provenance.corroboration_count(store, fid) == 0
    attach(store, fid, "migration-notice")
    assert provenance.corroboration_count(store, fid) == 0
    attach(store, fid, "ops-runbook")
    attach(store, fid, "monitoring-agent")
    assert provenance.corroboration_count(store, fid) == 2
    attach(store, fid, "ops-runbook", date="2026-04-01")     # repeat: not corroboration
    assert provenance.corroboration_count(store, fid) == 2


@pytest.mark.parametrize("names,expected", [
    ([], "no sources"),
    (["migration-notice"], "migration-notice (0.9)"),
    (["migration-notice", "ops-runbook"], "migration-notice (0.9), corroborated by ops-runbook"),
    (["migration-notice", "ops-runbook", "monitoring-agent"],
     "migration-notice (0.9), corroborated by ops-runbook and monitoring-agent"),
    (["monitoring-agent", "ops-runbook", "migration-notice", "slack-random"],
     "monitoring-agent (0.85), corroborated by ops-runbook, migration-notice and slack-random"),
])
def test_describe_sources(store, names, expected):
    fid = new_fact(store)
    for i, n in enumerate(names):
        attach(store, fid, n, date=f"2026-03-{i + 1:02d}")
    assert provenance.describe_sources(store, fid) == expected


# -- through the engine -----------------------------------------------------------------

def test_engine_reaches_the_demo_confidences_and_ignores_repeats(store):
    eng = Engine(store)
    claim = lambda src: Claim("prod-server-1", "python_version", "Python 3.12", src)
    fid = eng.ingest(claim("migration-notice"), now="2026-03-01").new_fact_id
    conf = lambda: store.get_fact(fid).confidence
    assert conf() == pytest.approx(0.9)
    eng.ingest(claim("ops-runbook"), now="2026-03-02")
    assert conf() == pytest.approx(0.99)
    eng.ingest(claim("monitoring-agent"), now="2026-03-03")
    assert conf() == pytest.approx(0.9985)
    out = eng.ingest(claim("ops-runbook"), now="2026-03-04")
    assert "same source" in out.outcome and conf() == pytest.approx(0.9985)
    assert provenance.describe_sources(store, fid) == (
        "migration-notice (0.9), corroborated by ops-runbook and monitoring-agent")
    assert math.isclose(conf(), provenance.confidence(store, fid))
