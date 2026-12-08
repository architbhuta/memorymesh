"""Dependency capture, staleness propagation and 'confirm still valid' (PLAN.md §6.6)."""
import pytest

from memorymesh import deps
from memorymesh.engine import Claim, Engine
from memorymesh.store import Store

PY = ("prod-server-1", "python_version", "global")
DB = ("prod-server-1", "database", "global")


@pytest.fixture
def store():
    s = Store()
    s.add_source("doc", "document", 0.9)
    s.add_source("chat", "chat", 0.4)
    return s


def fact(store, slot, value, *, status="ACTIVE", valid_from="2025-01-01", valid_to=None):
    s, a, c = slot
    return store.add_fact(subject=s, attribute=a, context=c, value=value, value_norm=value.lower(),
                          valid_from=valid_from, valid_to=valid_to, status=status,
                          confidence=0.9, observed_at=valid_from)


def replace(store, slot, old_id, value, date):
    """Do by hand what the engine does for a REPLACE; return (old, new) facts."""
    store.update_fact(old_id, valid_to=date, status="HISTORICAL")
    new_id = fact(store, slot, value, valid_from=date)
    return store.get_fact(old_id), store.get_fact(new_id)


def dependent(store, keys, now="2025-11-03", slot=("billing-api", "python_wheel_target", "global"),
              value="3.10"):
    fid = fact(store, slot, value, valid_from=now)
    deps.capture_dependencies(store, fid, keys, now)
    return fid


# -- capture -----------------------------------------------------------------------

def test_capture_assumes_the_current_active_value(store):
    fact(store, PY, "3.10")
    fid = dependent(store, [PY])
    (d,) = store.dependencies_of(fid)
    assert (d.dep_subject, d.dep_attribute, d.dep_context, d.assumed_value) == (*PY, "3.10")


def test_capture_ignores_historical_and_disputed_values(store):
    fact(store, PY, "3.8", status="HISTORICAL", valid_from="2024-01-01", valid_to="2025-01-01")
    fact(store, PY, "3.9", status="DISPUTED", valid_from="2025-06-01")
    fact(store, PY, "3.10", valid_from="2025-01-01")
    (d,) = store.dependencies_of(dependent(store, [PY]))
    assert d.assumed_value == "3.10"


def test_capture_with_no_active_fact_records_unknown(store):
    fact(store, PY, "3.9", status="DISPUTED")
    fid = dependent(store, [PY, DB])             # PY: only DISPUTED, DB: nothing at all
    assert [d.assumed_value for d in store.dependencies_of(fid)] == [deps.UNKNOWN, deps.UNKNOWN]
    assert deps.UNKNOWN == ""


def test_capture_one_row_per_key_and_duplicates_collapse(store):
    fact(store, PY, "3.10")
    fact(store, DB, "postgres")
    fid = dependent(store, [PY, DB, PY])
    assert [(d.dep_attribute, d.assumed_value) for d in store.dependencies_of(fid)] == [
        ("python_version", "3.10"), ("database", "postgres")]


def test_capture_respects_context(store):
    fact(store, ("prod-server-1", "python_version", "staging"), "3.11")
    fact(store, PY, "3.10")
    fid = dependent(store, [("prod-server-1", "python_version", "staging")])
    (d,) = store.dependencies_of(fid)
    assert (d.dep_context, d.assumed_value) == ("staging", "3.11")


def test_capture_uses_the_latest_active_value_when_a_slot_holds_several(store):
    fact(store, PY, "3.10", valid_from="2025-01-01")
    fact(store, PY, "3.11", valid_from="2025-06-01")
    (d,) = store.dependencies_of(dependent(store, [PY]))
    assert d.assumed_value == "3.11"


def test_capture_ignores_a_dependency_on_the_facts_own_slot(store):
    fid = fact(store, PY, "3.10")
    deps.capture_dependencies(store, fid, [PY], "2025-01-01")
    assert store.dependencies_of(fid) == []


def test_capture_with_no_keys_is_a_noop(store):
    fid = fact(store, PY, "3.10")
    deps.capture_dependencies(store, fid, [], "2025-01-01")
    assert store.all_dependencies() == []


# -- propagate ---------------------------------------------------------------------

def test_propagate_flags_a_dependent_with_the_full_reason(store):
    old = fact(store, PY, "3.10")
    dep_id = dependent(store, [PY])
    old, new = replace(store, PY, old, "3.12", "2026-03-01")
    assert deps.propagate(store, old, new, "2026-03-01") == [dep_id]
    assert store.get_fact(dep_id).stale_reason == (
        "Depends on prod-server-1.python_version (global), which changed from 3.10 to 3.12 on 2026-03-01")


def test_propagate_reports_the_effective_date_of_the_change(store):
    old = fact(store, PY, "3.10")
    dep_id = dependent(store, [PY])
    old, new = replace(store, PY, old, "3.12", "2026-03-01")
    deps.propagate(store, old, new, "2026-03-09")        # learned 8 days after it took effect
    assert store.get_fact(dep_id).stale_reason.endswith("on 2026-03-01")


def test_propagate_returns_every_flagged_dependent_sorted(store):
    old = fact(store, PY, "3.10")
    a = dependent(store, [PY], slot=("billing-api", "python_wheel_target", "global"))
    b = dependent(store, [PY], slot=("billing-api", "base_image", "global"), value="py310-slim")
    old, new = replace(store, PY, old, "3.12", "2026-03-01")
    assert deps.propagate(store, old, new, "2026-03-01") == sorted([a, b])
    assert all(f.is_stale for f in store.stale_facts())


def test_propagate_leaves_status_and_interval_of_the_dependent_alone(store):
    old = fact(store, PY, "3.10")
    dep_id = dependent(store, [PY])
    before = store.get_fact(dep_id)
    old, new = replace(store, PY, old, "3.12", "2026-03-01")
    deps.propagate(store, old, new, "2026-03-01")
    after = store.get_fact(dep_id)
    assert (after.status, after.valid_from, after.valid_to, after.value_norm, after.confidence) == (
        before.status, before.valid_from, before.valid_to, before.value_norm, before.confidence)


def test_propagate_does_not_flag_a_dependent_whose_assumption_still_holds(store):
    old = fact(store, PY, "3.10")
    dep_id = dependent(store, [PY])
    store.set_assumed_value(store.dependencies_of(dep_id)[0].id, "3.12")   # it already assumed 3.12
    old, new = replace(store, PY, old, "3.12", "2026-03-01")
    assert deps.propagate(store, old, new, "2026-03-01") == []
    assert store.get_fact(dep_id).stale_reason is None


def test_propagate_ignores_dependencies_on_other_slots_and_contexts(store):
    old = fact(store, PY, "3.10")
    fact(store, DB, "postgres")
    fact(store, ("prod-server-1", "python_version", "staging"), "3.10")
    on_db = dependent(store, [DB], slot=("a", "x", "global"))
    on_staging = dependent(store, [("prod-server-1", "python_version", "staging")], slot=("b", "x", "global"))
    old, new = replace(store, PY, old, "3.12", "2026-03-01")
    assert deps.propagate(store, old, new, "2026-03-01") == []
    assert store.stale_facts() == []
    assert on_db and on_staging


def test_propagate_follows_the_context_of_the_changed_slot(store):
    staging = ("prod-server-1", "python_version", "staging")
    fact(store, PY, "3.10")
    old = fact(store, staging, "3.10")
    on_global = dependent(store, [PY], slot=("a", "x", "global"))
    on_staging = dependent(store, [staging], slot=("b", "x", "global"))
    old, new = replace(store, staging, old, "3.12", "2026-03-01")
    assert deps.propagate(store, old, new, "2026-03-01") == [on_staging]
    assert store.get_fact(on_global).stale_reason is None
    assert "(staging)" in store.get_fact(on_staging).stale_reason


def test_propagate_skips_unknown_assumptions(store):
    dep_id = dependent(store, [PY])                       # no value for PY yet: UNKNOWN
    old = fact(store, PY, "3.10")
    old, new = replace(store, PY, old, "3.12", "2026-03-01")
    assert deps.propagate(store, old, new, "2026-03-01") == []
    assert store.get_fact(dep_id).stale_reason is None


@pytest.mark.parametrize("status", ["HISTORICAL", "DISPUTED"])
def test_propagate_does_not_flag_dependents_that_are_not_active(store, status):
    old = fact(store, PY, "3.10")
    dep_id = dependent(store, [PY])
    store.update_fact(dep_id, status=status)
    old, new = replace(store, PY, old, "3.12", "2026-03-01")
    assert deps.propagate(store, old, new, "2026-03-01") == []
    assert store.get_fact(dep_id).stale_reason is None


def test_propagate_collects_one_reason_per_changed_dependency(store):
    py, db = fact(store, PY, "3.10"), fact(store, DB, "mysql")
    dep_id = dependent(store, [PY, DB])
    o, n = replace(store, PY, py, "3.12", "2026-03-01")
    deps.propagate(store, o, n, "2026-03-01")
    o, n = replace(store, DB, db, "postgres", "2026-04-01")
    assert deps.propagate(store, o, n, "2026-04-01") == [dep_id]
    reason = store.get_fact(dep_id).stale_reason
    assert reason == (
        "Depends on prod-server-1.python_version (global), which changed from 3.10 to 3.12 on 2026-03-01; "
        "Depends on prod-server-1.database (global), which changed from mysql to postgres on 2026-04-01")


def test_a_second_change_to_the_same_dependency_replaces_its_reason(store):
    old = fact(store, PY, "3.10")
    dep_id = dependent(store, [PY])
    o, n = replace(store, PY, old, "3.12", "2026-03-01")
    deps.propagate(store, o, n, "2026-03-01")
    o, n = replace(store, PY, n.id, "3.13", "2026-06-01")
    deps.propagate(store, o, n, "2026-06-01")
    # one segment, measured against what the dependent originally assumed
    assert store.get_fact(dep_id).stale_reason == (
        "Depends on prod-server-1.python_version (global), which changed from 3.10 to 3.13 on 2026-06-01")


def test_flagging_twice_does_not_duplicate_the_reason(store):
    old = fact(store, PY, "3.10")
    dep_id = dependent(store, [PY])
    o, n = replace(store, PY, old, "3.12", "2026-03-01")
    deps.propagate(store, o, n, "2026-03-01")
    first = store.get_fact(dep_id).stale_reason
    deps.propagate(store, o, n, "2026-03-01")
    assert store.get_fact(dep_id).stale_reason == first



def test_rolling_back_to_the_assumed_value_clears_the_flag(store):
    old = fact(store, PY, "3.10")
    dep_id = dependent(store, [PY])
    o, n = replace(store, PY, old, "3.12", "2026-03-01")
    deps.propagate(store, o, n, "2026-03-01")
    o, n = replace(store, PY, n.id, "3.10", "2026-04-01")
    assert deps.propagate(store, o, n, "2026-04-01") == []
    assert store.get_fact(dep_id).stale_reason is None


def test_rolling_back_one_dependency_keeps_the_other_reason(store):
    py, db = fact(store, PY, "3.10"), fact(store, DB, "mysql")
    dep_id = dependent(store, [PY, DB])
    o, n = replace(store, PY, py, "3.12", "2026-03-01")
    deps.propagate(store, o, n, "2026-03-01")
    o2, n2 = replace(store, DB, db, "postgres", "2026-03-02")
    deps.propagate(store, o2, n2, "2026-03-02")
    o, n = replace(store, PY, n.id, "3.10", "2026-04-01")
    deps.propagate(store, o, n, "2026-04-01")
    assert store.get_fact(dep_id).stale_reason == (
        "Depends on prod-server-1.database (global), which changed from mysql to postgres on 2026-03-02")


def test_a_matching_value_leaves_an_unrelated_reason_alone(store):
    py, db = fact(store, PY, "3.10"), fact(store, DB, "mysql")
    dep_id = dependent(store, [PY, DB])
    o, n = replace(store, DB, db, "postgres", "2026-03-02")
    deps.propagate(store, o, n, "2026-03-02")
    before = store.get_fact(dep_id).stale_reason
    o, n = replace(store, PY, py, "3.10", "2026-04-01")      # same value again: nothing changed
    assert deps.propagate(store, o, n, "2026-04-01") == []
    assert store.get_fact(dep_id).stale_reason == before

# -- confirm_still_valid -----------------------------------------------------------

def stale_setup(store):
    old = fact(store, PY, "3.10")
    dep_id = dependent(store, [PY])
    o, n = replace(store, PY, old, "3.12", "2026-03-01")
    deps.propagate(store, o, n, "2026-03-01")
    return dep_id, n


def test_confirm_clears_the_flag_and_refreshes_the_assumption(store):
    dep_id, _ = stale_setup(store)
    out = deps.confirm_still_valid(store, dep_id, "2026-03-05")
    assert out.stale_reason is None and store.get_fact(dep_id).stale_reason is None
    assert [d.assumed_value for d in store.dependencies_of(dep_id)] == ["3.12"]


def test_after_confirming_only_later_changes_flag_again(store):
    dep_id, n = stale_setup(store)
    deps.confirm_still_valid(store, dep_id, "2026-03-05")
    o, n2 = replace(store, PY, n.id, "3.13", "2026-06-01")
    assert deps.propagate(store, o, n2, "2026-06-01") == [dep_id]
    assert "changed from 3.12 to 3.13" in store.get_fact(dep_id).stale_reason


def test_confirm_refreshes_every_dependency_of_the_fact(store):
    py, db = fact(store, PY, "3.10"), fact(store, DB, "mysql")
    dep_id = dependent(store, [PY, DB])
    o, n = replace(store, PY, py, "3.12", "2026-03-01")
    deps.propagate(store, o, n, "2026-03-01")
    replace(store, DB, db, "postgres", "2026-04-01")     # DB changed too, not yet propagated
    deps.confirm_still_valid(store, dep_id, "2026-04-02")
    assert {d.dep_attribute: d.assumed_value for d in store.dependencies_of(dep_id)} == {
        "python_version": "3.12", "database": "postgres"}


def test_confirm_binds_an_unknown_assumption(store):
    dep_id = dependent(store, [PY])
    fact(store, PY, "3.12", valid_from="2026-03-01")
    deps.confirm_still_valid(store, dep_id, "2026-03-05")
    assert [d.assumed_value for d in store.dependencies_of(dep_id)] == ["3.12"]


def test_confirm_on_a_fresh_fact_is_harmless(store):
    fact(store, PY, "3.10")
    dep_id = dependent(store, [PY])
    deps.confirm_still_valid(store, dep_id, "2025-12-01")
    assert store.get_fact(dep_id).stale_reason is None
    assert [d.assumed_value for d in store.dependencies_of(dep_id)] == ["3.10"]


def test_confirm_unknown_fact_raises(store):
    with pytest.raises(KeyError):
        deps.confirm_still_valid(store, 999, "2026-01-01")


# -- through the engine (default hooks) ---------------------------------------------

@pytest.fixture
def eng(store):
    return Engine(store)


def seed(eng):
    """prod-server-1 runs 3.10 (doc); billing-api's wheel target depends on it."""
    eng.ingest(Claim("prod-server-1", "python_version", "Python 3.10", "doc"), now="2025-01-01")
    out = eng.ingest(Claim("billing-api", "python_wheel_target", "3.10", "doc",
                           depends_on=({"subject": "Prod Server 1", "attribute": "py version"},)),
                     now="2025-11-03")
    return out.new_fact_id


def test_engine_captures_normalized_dependencies_at_ingest(eng, store):
    dep_id = seed(eng)
    (d,) = store.dependencies_of(dep_id)
    assert (d.dep_subject, d.dep_attribute, d.dep_context, d.assumed_value) == (*PY, "3.10")


def test_engine_replace_flags_the_dependent(eng, store):
    dep_id = seed(eng)
    out = eng.ingest(Claim("prod-server-1", "python_version", "Python 3.12", "doc",
                           effective_date="2026-03-01"), now="2026-03-01")
    assert out.action == "REPLACE" and out.stale == (dep_id,)
    reason = store.get_fact(dep_id).stale_reason
    assert all(s in reason for s in ("prod-server-1", "python_version", "3.10", "3.12"))


def test_engine_modify_does_not_flag(eng, store):
    eng.ingest(Claim("prod-server-1", "database", "Postgres 15", "doc"), now="2025-01-01")
    dep = eng.ingest(Claim("billing-api", "migrations_tool", "alembic for Postgres 15", "doc",
                           depends_on=({"subject": "prod-server-1", "attribute": "database"},)),
                     now="2025-11-03").new_fact_id
    out = eng.ingest(Claim("prod-server-1", "database", "Postgres 15 with pgvector", "doc"),
                     now="2026-03-01")
    assert out.rule == "R4-superset" and out.action == "MODIFY" and out.stale == ()
    assert store.get_fact(dep).stale_reason is None


def test_engine_out_of_order_insert_does_not_flag(eng, store):
    dep_id = seed(eng)
    eng.ingest(Claim("prod-server-1", "python_version", "Python 3.12", "doc",
                     effective_date="2026-03-01"), now="2026-03-01")
    store.update_fact(dep_id, stale_reason=None)          # start clean after the real change
    out = eng.ingest(Claim("prod-server-1", "python_version", "Python 3.8", "doc",
                           effective_date="2024-06-01"), now="2026-03-02")
    assert out.rule == "R5-out-of-order" and out.stale == ()
    assert store.get_fact(dep_id).stale_reason is None


def test_engine_disputed_fact_does_not_flag_until_promoted(eng, store):
    dep_id = seed(eng)
    out = eng.ingest(Claim("prod-server-1", "python_version", "Python 3.12", "chat"), now="2026-03-01")
    assert out.rule == "R6-trust-gap" and out.new_status == "DISPUTED" and out.stale == ()
    assert store.get_fact(dep_id).stale_reason is None

    # an independent sensor lifts 3.12 to 0.91, past the 3.10 fact's 0.9: the dispute is promoted
    store.add_source("sensor", "sensor", 0.85)
    out = eng.ingest(Claim("prod-server-1", "python_version", "Python 3.12", "sensor"), now="2026-03-02")
    assert "promoted" in out.refs and out.stale == (dep_id,)
    assert "changed from 3.10 to 3.12" in store.get_fact(dep_id).stale_reason


def test_engine_rollback_clears_the_stale_answer(eng, store):
    from memorymesh.retrieval import ask
    dep_id = seed(eng)
    eng.ingest(Claim("prod-server-1", "python_version", "Python 3.12", "doc"), now="2026-03-01")
    assert store.get_fact(dep_id).stale_reason is not None
    eng.ingest(Claim("prod-server-1", "python_version", "Python 3.10", "doc"), now="2026-04-01")
    assert store.get_fact(dep_id).stale_reason is None
    assert ask(store, "Which facts might be outdated?", now="2026-04-02").answer == \
        "Nothing is flagged as possibly outdated."
