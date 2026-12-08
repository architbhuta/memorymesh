import sqlite3

import pytest

from memorymesh.store import Store


@pytest.fixture
def store():
    s = Store()
    yield s
    s.close()


def fact(store, **kw):
    base = dict(subject="prod-server-1", attribute="python_version", context="global",
                value="Python 3.10", value_norm="3.10", raw_text="raw", valid_from="2025-11-01",
                status="ACTIVE", confidence=0.9, observed_at="2025-11-01")
    base.update(kw)
    return store.add_fact(**base)


# -- sources --------------------------------------------------------------------

def test_add_source_is_get_or_create(store):
    a = store.add_source("ops-runbook", "document")
    assert store.add_source("ops-runbook", "chat", 0.1) == a          # existing keeps stored values
    s = store.get_source("ops-runbook")
    assert (s.kind, s.trust) == ("document", 0.9)
    assert store.get_source(a) == s and store.get_source("nope") is None


def test_source_trust_defaults_by_kind_and_can_be_explicit(store):
    store.add_source("a", "chat")
    store.add_source("b", "document", 0.77)
    assert store.get_source("a").trust == 0.4
    assert store.get_source("b").trust == 0.77
    assert [s.name for s in store.list_sources()] == ["a", "b"]


def test_source_trust_out_of_range_rejected(store):
    with pytest.raises(sqlite3.IntegrityError):
        store.add_source("x", "document", 1.5)


# -- facts ---------------------------------------------------------------------

def test_add_get_fact_roundtrip(store):
    fid = fact(store)
    f = store.get_fact(fid)
    assert (f.subject, f.attribute, f.context, f.value_norm) == ("prod-server-1", "python_version", "global", "3.10")
    assert f.valid_to is None and f.stale_reason is None and not f.is_stale
    assert f.slot == ("prod-server-1", "python_version", "global")
    assert store.get_fact(999) is None


@pytest.mark.parametrize("kw", [
    {"status": "BOGUS"},
    {"confidence": 1.2},
    {"valid_to": "2025-10-01"},       # before valid_from
])
def test_fact_constraints(store, kw):
    with pytest.raises(sqlite3.IntegrityError):
        fact(store, **kw)


def test_zero_length_interval_allowed(store):
    fid = fact(store, valid_to="2025-11-01")        # replaced on the day it started
    assert store.get_fact(fid).valid_to == "2025-11-01"


def test_update_fact(store):
    fid = fact(store)
    store.update_fact(fid, status="HISTORICAL", valid_to="2026-03-01", stale_reason="why")
    f = store.get_fact(fid)
    assert (f.status, f.valid_to, f.stale_reason, f.is_stale) == ("HISTORICAL", "2026-03-01", "why", True)
    store.update_fact(fid, stale_reason=None)
    assert not store.get_fact(fid).is_stale
    store.update_fact(fid)                            # no-op


def test_update_fact_rejects_unknown_columns_and_missing_rows(store):
    fid = fact(store)
    with pytest.raises(ValueError):
        store.update_fact(fid, id=5)
    with pytest.raises(ValueError):
        store.update_fact(fid, **{"status = 'x' --": 1})   # column names are whitelisted, not interpolated
    with pytest.raises(KeyError):
        store.update_fact(999, status="ACTIVE")


def test_update_fact_enforces_constraints(store):
    fid = fact(store)
    with pytest.raises(sqlite3.IntegrityError):
        store.update_fact(fid, status="NOPE")


def test_slot_facts_ordered_and_filtered(store):
    b = fact(store, value_norm="3.12", valid_from="2026-03-01")
    a = fact(store, value_norm="3.10", valid_from="2025-11-01", status="HISTORICAL", valid_to="2026-03-01")
    c = fact(store, value_norm="3.8", valid_from="2026-04-20", status="DISPUTED")
    fact(store, context="staging", valid_from="2025-01-01")             # other context
    fact(store, attribute="os", valid_from="2025-01-01")                # other attribute
    slot = ("prod-server-1", "python_version", "global")
    assert [f.id for f in store.slot_facts(*slot)] == [a, b, c]
    assert [f.id for f in store.slot_facts(*slot, statuses=["ACTIVE"])] == [b]
    assert [f.id for f in store.slot_facts(*slot, statuses=["ACTIVE", "DISPUTED"])] == [b, c]
    assert store.slot_facts(*slot, statuses=[]) == []


def test_other_context_facts_only_active_and_other_context(store):
    prod = fact(store, context="production")
    stg = fact(store, context="staging")
    fact(store, context="old", status="HISTORICAL", valid_to="2025-12-01")
    fact(store, subject="other-server", context="qa")
    assert [f.id for f in store.other_context_facts("prod-server-1", "python_version", "production")] == [stg]
    assert [f.id for f in store.other_context_facts("prod-server-1", "python_version", "staging")] == [prod]
    assert store.other_context_facts("prod-server-1", "python_version", "zzz") != []


def test_status_stale_and_listing_queries(store):
    a = fact(store)
    b = fact(store, status="DISPUTED", subject="x")
    c = fact(store, stale_reason="because", attribute="os")
    assert [f.id for f in store.facts_with_status("DISPUTED")] == [b]
    assert [f.id for f in store.stale_facts()] == [c]
    assert [f.id for f in store.all_facts()] == [a, b, c]
    assert store.subjects() == ["prod-server-1", "x"]
    assert store.attributes_for_subject("prod-server-1") == ["os", "python_version"]
    assert ("x", "python_version", "global") in store.slots()


# -- provenance ----------------------------------------------------------------

def test_attach_source_dedupes_same_source(store):
    fid = fact(store)
    s1, s2 = store.add_source("a", "document"), store.add_source("b", "chat")
    assert store.attach_source(fid, s1, "2025-11-01", "first") is True
    assert store.attach_source(fid, s1, "2026-01-01", "again") is False       # same source: not corroboration
    assert store.attach_source(fid, s2, "2026-02-01", "second") is True
    rows = store.fact_sources(fid)
    assert [(r.source_name, r.trust, r.raw_text) for r in rows] == [("a", 0.9, "first"), ("b", 0.4, "second")]


def test_attach_source_requires_real_fact_and_source(store):
    s = store.add_source("a", "document")
    with pytest.raises(sqlite3.IntegrityError):
        store.attach_source(999, s, "2025-11-01")
    with pytest.raises(sqlite3.IntegrityError):
        store.attach_source(fact(store), 999, "2025-11-01")


# -- links / dependencies / decisions -------------------------------------------

def test_links_idempotent_validated_and_queryable(store):
    a, b, c = fact(store), fact(store, value_norm="3.12"), fact(store, value_norm="3.11")
    l1 = store.add_link(b, a, "SUPERSEDES")
    assert store.add_link(b, a, "SUPERSEDES") == l1
    store.add_link(c, a, "PRECEDES")
    assert len(store.links()) == 2
    assert {(l.from_fact, l.to_fact, l.type) for l in store.links(a)} == {(b, a, "SUPERSEDES"), (c, a, "PRECEDES")}
    assert [l.type for l in store.links(c)] == ["PRECEDES"]
    with pytest.raises(sqlite3.IntegrityError):
        store.add_link(a, b, "LOVES")
    with pytest.raises(sqlite3.IntegrityError):
        store.add_link(a, 999, "REFINES")


def test_dependencies(store):
    billing = fact(store, subject="billing-api", attribute="python_wheel_target")
    d = store.add_dependency(billing, "prod-server-1", "python_version", "global", "3.10")
    [dep] = store.dependencies_of(billing)
    assert (dep.id, dep.assumed_value) == (d, "3.10")
    assert [x.fact_id for x in store.dependents_of("prod-server-1", "python_version", "global")] == [billing]
    assert store.dependents_of("prod-server-1", "python_version", "staging") == []
    store.set_assumed_value(d, "3.12")
    assert store.dependencies_of(billing)[0].assumed_value == "3.12"
    assert len(store.all_dependencies()) == 1


def test_decisions_log(store):
    a = fact(store)
    store.add_decision(action="ADD", outcome="inserted ACTIVE", rule="R2-empty-slot", created_at="2025-11-01", new_fact_id=a)
    store.add_decision(action="REJECT", outcome="corroborated", rule="R1-duplicate", created_at="2026-03-05",
                       existing_fact_id=a, reason="same value", used_llm=True)
    d1, d2 = store.decisions()
    assert (d1.action, d1.rule, d1.used_llm, d1.new_fact_id, d1.existing_fact_id) == ("ADD", "R2-empty-slot", False, a, None)
    assert (d2.used_llm, d2.new_fact_id, d2.existing_fact_id, d2.reason) == (True, None, a, "same value")
    with pytest.raises(sqlite3.IntegrityError):
        store.add_decision(action="EXPLODE", outcome="x", rule="x", created_at="x")


# -- transactions and reset --------------------------------------------------------

def test_transaction_commits_together(store, tmp_path):
    path = str(tmp_path / "t.db")
    s = Store(path)
    with s.transaction():
        a = fact(s)
        s.add_link(a, fact(s, value_norm="3.12"), "SUPERSEDES")
        assert s.db.in_transaction           # nothing committed yet
    other = Store(path)                      # a second connection sees it only after commit
    assert len(other.all_facts()) == 2 and len(other.links()) == 1


def test_transaction_rolls_back_on_error(store):
    fact(store)
    with pytest.raises(RuntimeError):
        with store.transaction():
            fact(store, value_norm="3.12")
            store.update_fact(1, status="HISTORICAL")
            raise RuntimeError("boom")
    assert len(store.all_facts()) == 1 and store.get_fact(1).status == "ACTIVE"


def test_transaction_rolls_back_on_constraint_failure(store):
    with pytest.raises(sqlite3.IntegrityError):
        with store.transaction():
            fact(store)
            fact(store, status="BOGUS")
    assert store.all_facts() == []


def test_nested_transactions_commit_once_at_the_outside(store):
    with store.transaction():
        with store.transaction():
            fact(store)
        assert store.db.in_transaction       # inner exit must not commit
    assert not store.db.in_transaction and len(store.all_facts()) == 1


def test_mutations_commit_immediately_outside_transactions(store):
    fact(store)
    assert not store.db.in_transaction


def test_reset_clears_everything(store):
    a = fact(store)
    s = store.add_source("a", "document")
    store.attach_source(a, s, "2025-11-01")
    store.add_link(a, fact(store, value_norm="x"), "REFINES")
    store.add_dependency(a, "s", "a", "global", "1")
    store.add_decision(action="ADD", outcome="o", rule="r", created_at="d", new_fact_id=a)
    store.reset()
    assert (store.all_facts(), store.links(), store.all_dependencies(), store.decisions(), store.list_sources()) == ([], [], [], [], [])
    assert store.get_fact(fact(store)) is not None       # still usable


def test_file_database_persists(tmp_path):
    path = str(tmp_path / "m.db")
    s = Store(path)
    fact(s)
    s.close()
    assert len(Store(path).all_facts()) == 1


# -- the dataset's expected final state loads into the store and queries as specified -----

def load_final_state(store, demo_facts):
    ids = {}
    for sname in demo_facts["sources"]:
        store.add_source(sname["name"], sname["kind"], sname["trust"])
    recs = {r["id"]: r for r in demo_facts["records"]}
    for rid, st in demo_facts["final_state"].items():
        subject, attribute, context = st["slot"]
        ids[rid] = store.add_fact(
            subject=subject, attribute=attribute, context=context,
            value=recs[rid]["fact"]["value"], value_norm=st["value_norm"],
            raw_text=recs[rid]["raw_text"], valid_from=st["valid_from"], valid_to=st["valid_to"],
            status=st["status"], confidence=st["confidence"], observed_at=recs[rid]["observed_at"],
            stale_reason="stale" if st["stale"] else None)
        for src in st["sources"]:
            store.attach_source(ids[rid], store.add_source(src, "document"), recs[rid]["observed_at"])
    for l in demo_facts["final_links"]:
        store.add_link(ids[l["from"]], ids[l["to"]], l["type"])
    for d in demo_facts["final_dependencies"]:
        store.add_dependency(ids[d["fact"]], d["dep_subject"], d["dep_attribute"], d["dep_context"], d["assumed_value"])
    return ids


def test_expected_final_state_roundtrips_through_store(store, demo_facts):
    ids = load_final_state(store, demo_facts)
    final = demo_facts["final_state"]

    # every expected fact is stored and its slot timeline chains with no gaps
    assert len(store.all_facts()) == len(final)
    timeline = store.slot_facts("prod-server-1", "python_version", "global", statuses=["ACTIVE", "HISTORICAL"])
    assert [f.value_norm for f in timeline] == ["3.10", "3.11", "3.12"]
    assert [(f.valid_from, f.valid_to) for f in timeline] == [
        ("2025-11-01", "2026-01-15"), ("2026-01-15", "2026-03-01"), ("2026-03-01", None)]
    assert [f.value_norm for f in store.facts_with_status("DISPUTED")] == ["3.8"]
    assert [f.id for f in store.stale_facts()] == [ids["r03"]]

    # multi-valued slot holds two ACTIVE facts; contexts are separate slots
    assert sorted(f.value_norm for f in store.slot_facts("team", "chat_tools", "global", ["ACTIVE"])) == ["discord", "slack"]
    prod_db = store.slot_facts("billing-api", "database", "production", ["ACTIVE"])
    assert [f.value_norm for f in prod_db] == ["postgres 15.4 with pgvector"]
    assert [f.value_norm for f in store.other_context_facts("billing-api", "database", "production")] == ["postgres 15.4"]

    # provenance and confidence data survive
    assert sorted(s.source_name for s in store.fact_sources(ids["r09"])) == ["migration-notice", "monitoring-agent", "ops-runbook"]
    assert store.get_fact(ids["r09"]).confidence == pytest.approx(0.9985)

    # links and dependency lookup
    assert {(l.from_fact, l.to_fact, l.type) for l in store.links()} == {
        (ids[l["from"]], ids[l["to"]], l["type"]) for l in demo_facts["final_links"]}
    [dep] = store.dependents_of("prod-server-1", "python_version", "global")
    assert dep.fact_id == ids["r03"] and dep.assumed_value == "3.10"
