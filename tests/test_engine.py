"""Engine rules R1..R7 (PLAN.md §6.3). Each test asserts action, rule and the resulting
statuses/intervals of every affected fact."""
import pytest

from memorymesh import temporal
from memorymesh.engine import Claim, Engine, Hooks
from memorymesh.llm import LLMError
from memorymesh.store import Store

PY = ("prod-server-1", "python_version", "global")
SOURCES = [("ops-runbook", "document", 0.9), ("migration-notice", "document", 0.9),
           ("eng-wiki", "document", 0.85), ("monitoring-agent", "sensor", 0.85),
           ("team-lead", "human", 0.7), ("lead-2", "human", 0.7), ("lead-3", "human", 0.7),
           ("slack-random", "chat", 0.4), ("doc-60", "document", 0.6)]


class RecordingHooks(Hooks):
    def __init__(self):
        self.captured, self.propagated = [], []

    def capture_dependencies(self, store, fact_id, keys, now):
        self.captured.append((fact_id, list(keys), now))

    def propagate(self, store, old, new, now):
        self.propagated.append((old.id, new.id, old.value_norm, new.value_norm, now))
        return [999]


@pytest.fixture
def store():
    s = Store()
    for name, kind, trust in SOURCES:
        s.add_source(name, kind, trust)
    yield s
    s.close()


@pytest.fixture
def hooks():
    return RecordingHooks()


@pytest.fixture
def eng(store, hooks):
    return Engine(store, hooks=hooks)


def claim(value, source="ops-runbook", subject="prod-server-1", attribute="python_version",
          context=None, date=None, **kw):
    return Claim(subject=subject, attribute=attribute, value=value, source=source,
                 context=context, effective_date=date, raw_text=f"{subject} {attribute} {value}", **kw)


def get(store, fid):
    return store.get_fact(fid)


def py_timeline(eng):
    """Build 3.10 (2025-11-01, ops-runbook) -> 3.12 (2026-03-01, migration-notice)."""
    a = eng.ingest(claim("Python 3.10"), now="2025-11-01")
    b = eng.ingest(claim("Python 3.12", source="migration-notice", date="2026-03-01"), now="2026-03-01")
    return a.new_fact_id, b.new_fact_id


# -- R2 -------------------------------------------------------------------------

def test_r2_empty_slot_adds_active_from_observed_at(eng, store):
    out = eng.ingest(claim("Python 3.10"), now="2025-11-01")
    assert (out.action, out.rule, out.new_status, out.used_llm) == ("ADD", "R2-empty-slot", "ACTIVE", False)
    f = get(store, out.new_fact_id)
    assert (f.slot, f.value, f.value_norm) == (PY, "Python 3.10", "3.10")
    assert (f.valid_from, f.valid_to, f.observed_at, f.confidence) == ("2025-11-01", None, "2025-11-01", 0.9)
    assert [s.source_name for s in store.fact_sources(f.id)] == ["ops-runbook"]
    [d] = store.decisions()
    assert (d.id, d.new_fact_id, d.action, d.rule, d.existing_fact_id) == \
        (out.decision_id, f.id, "ADD", "R2-empty-slot", None)


def test_r2_effective_date_sets_valid_from(eng, store):
    out = eng.ingest(claim("3.12", date="2026-02-01"), now="2026-03-01")
    f = get(store, out.new_fact_id)
    assert (f.valid_from, f.observed_at) == ("2026-02-01", "2026-03-01")


def test_r2_other_context_coexists(eng, store):
    a = eng.ingest(claim("Postgres", subject="billing-api", attribute="database", context="production"), "2025-11-05")
    b = eng.ingest(claim("SQLite", subject="billing-api", attribute="db", context="Staging"), "2025-11-05")
    assert (b.action, b.rule, b.new_status) == ("COEXIST", "R2-other-context", "ACTIVE")
    assert get(store, b.new_fact_id).slot == ("billing-api", "database", "staging")
    assert get(store, a.new_fact_id).status == "ACTIVE"


# -- R3 -------------------------------------------------------------------------

def test_r3_multi_valued_coexists(eng, store):
    a = eng.ingest(claim("Slack", source="team-lead", subject="team", attribute="chat_tools"), "2025-11-10")
    b = eng.ingest(claim("Discord", source="team-lead", subject="team", attribute="messaging"), "2026-01-08")
    assert (b.action, b.rule, b.new_status) == ("COEXIST", "R3-multi-valued", "ACTIVE")
    assert [f.value_norm for f in store.slot_facts("team", "chat_tools", "global", ["ACTIVE"])] == ["slack", "discord"]
    assert get(store, a.new_fact_id).valid_to is None


def test_r3_even_a_weak_source_adds_to_multi_valued(eng, store):
    eng.ingest(claim("Slack", source="ops-runbook", subject="team", attribute="chat_tools"), "2025-11-10")
    out = eng.ingest(claim("Teams", source="slack-random", subject="team", attribute="chat_tools"), "2025-11-11")
    assert out.rule == "R3-multi-valued"


# -- R1 -------------------------------------------------------------------------

def test_r1_duplicate_via_alias_and_normalization_corroborates(eng, store):
    _, new = py_timeline(eng)
    out = eng.ingest(claim("3.12", source="ops-runbook", attribute="py version"), "2026-03-05")
    assert (out.action, out.rule, out.new_fact_id, out.new_status) == ("REJECT", "R1-duplicate", None, None)
    assert out.refs == {"corroborates": new} and out.existing_fact_id == new
    assert get(store, new).confidence == pytest.approx(0.99)
    out = eng.ingest(claim("3.12.0", source="monitoring-agent", attribute="python"), "2026-05-02")
    assert out.rule == "R1-duplicate"
    assert get(store, new).confidence == pytest.approx(0.9985)
    assert len(store.all_facts()) == 2 and "0.99 -> 0.9985" in out.outcome


def test_r1_same_source_repeat_does_not_raise_confidence(eng, store):
    a = eng.ingest(claim("Slack", source="team-lead", subject="team", attribute="chat_tools"), "2025-11-10")
    out = eng.ingest(claim("slack", source="team-lead", subject="team", attribute="chat_tools"), "2026-03-10")
    assert (out.action, out.rule) == ("REJECT", "R1-duplicate")
    assert get(store, a.new_fact_id).confidence == 0.7
    assert "same source" in out.outcome
    assert len(store.fact_sources(a.new_fact_id)) == 1


def test_r1_corroborates_historical_fact_when_date_inside_its_interval(eng, store):
    old, new = py_timeline(eng)
    out = eng.ingest(claim("3.10", source="monitoring-agent", date="2025-12-01"), "2026-04-12")
    assert (out.rule, out.refs) == ("R1-duplicate", {"corroborates": old})
    f = get(store, old)
    assert (f.status, f.confidence) == ("HISTORICAL", pytest.approx(0.985))
    assert get(store, new).confidence == 0.9


def test_r1_active_value_dated_before_its_start_is_still_a_duplicate(eng, store):
    _, new = py_timeline(eng)                                    # 3.12 from 2026-03-01
    out = eng.ingest(claim("3.12", source="eng-wiki", date="2026-02-20"), "2026-03-04")
    assert (out.rule, out.refs) == ("R1-duplicate", {"corroborates": new})
    assert len(store.all_facts()) == 2
    # the reason must not claim the fact already covered 2026-02-20: it starts 2026-03-01
    assert "for 2026-02-20" not in out.reason
    assert "since 2026-03-01" in out.reason and "2026-02-20" in out.reason


def test_old_value_after_its_interval_is_a_rollback_not_a_duplicate(eng, store, hooks):
    old, new = py_timeline(eng)
    out = eng.ingest(claim("Python 3.10", source="migration-notice", date="2026-05-01"), "2026-05-01")
    assert (out.action, out.rule, out.refs) == ("REPLACE", "R7-replace", {"supersedes": new})
    assert out.new_fact_id not in (old, new)
    assert get(store, new).valid_to == "2026-05-01"
    assert [f.value_norm for f in temporal.timeline(store, *PY)] == ["3.10", "3.12", "3.10"]


# -- R4 / R7 --------------------------------------------------------------------

def test_r4_superset_modifies_with_refines_link(eng, store, hooks):
    a = eng.ingest(claim("Postgres", source="eng-wiki", subject="billing-api", attribute="database",
                         context="production"), "2025-11-05")
    out = eng.ingest(claim("Postgres 15.4 with pgvector", source="eng-wiki", subject="billing-api",
                           attribute="db", context="production"), "2026-02-12")
    assert (out.action, out.rule, out.new_status, out.refs) == \
        ("MODIFY", "R4-superset", "ACTIVE", {"refines": a.new_fact_id})
    old, new = get(store, a.new_fact_id), get(store, out.new_fact_id)
    assert (old.status, old.valid_to) == ("HISTORICAL", "2026-02-12")
    assert (new.value_norm, new.valid_from, new.valid_to) == ("postgres 15.4 with pgvector", "2026-02-12", None)
    assert [(l.from_fact, l.to_fact, l.type) for l in store.links()] == [(new.id, old.id, "REFINES")]
    assert hooks.propagated == []           # MODIFY does not propagate staleness


def test_r7_replace_closes_old_and_propagates(eng, store, hooks):
    old, new = py_timeline(eng)
    o, n = get(store, old), get(store, new)
    assert (o.status, o.valid_from, o.valid_to) == ("HISTORICAL", "2025-11-01", "2026-03-01")
    assert (n.status, n.valid_from, n.valid_to) == ("ACTIVE", "2026-03-01", None)
    d = store.decisions()[-1]
    assert (d.action, d.rule, d.new_fact_id, d.existing_fact_id) == ("REPLACE", "R7-replace", new, old)
    assert [(l.from_fact, l.to_fact, l.type) for l in store.links()] == [(new, old, "SUPERSEDES")]
    assert hooks.propagated == [(old, new, "3.10", "3.12", "2026-03-01")]


def test_r7_text_values_replace_not_modify(eng, store):
    eng.ingest(claim("Ubuntu 22.04", attribute="os"), "2025-11-02")
    out = eng.ingest(claim("Ubuntu 24.04", source="migration-notice", attribute="os", date="2026-03-01"), "2026-03-01")
    assert (out.action, out.rule) == ("REPLACE", "R7-replace")
    assert out.stale == (999,)              # whatever propagate returned is reported


def test_r7_moderate_trust_gap_still_replaces(eng, store):
    a = eng.ingest(claim("SQLite", source="eng-wiki", subject="billing-api", attribute="database",
                         context="staging"), "2025-11-05")
    out = eng.ingest(claim("Postgres 15.4", source="team-lead", subject="billing-api",
                           attribute="database", context="staging"), "2026-05-10")
    assert (out.action, out.rule, out.refs) == ("REPLACE", "R7-replace", {"supersedes": a.new_fact_id})


# -- R5 -------------------------------------------------------------------------

def test_r5_out_of_order_inserts_into_gap_and_truncates_predecessor(eng, store, hooks):
    old, new = py_timeline(eng)
    hooks.propagated.clear()
    out = eng.ingest(claim("Python 3.11", source="eng-wiki", date="2026-01-15"), "2026-04-10")
    assert (out.action, out.rule, out.new_status) == ("COEXIST", "R5-out-of-order", "HISTORICAL")
    assert out.refs == {"truncates": old, "precedes": new} and out.existing_fact_id == old
    f = get(store, out.new_fact_id)
    assert (f.valid_from, f.valid_to) == ("2026-01-15", "2026-03-01")
    assert get(store, old).valid_to == "2026-01-15"
    a = get(store, new)
    assert (a.status, a.valid_from, a.valid_to) == ("ACTIVE", "2026-03-01", None)
    assert (f.id, new, "PRECEDES") in [(l.from_fact, l.to_fact, l.type) for l in store.links()]
    assert hooks.propagated == []
    assert [x.value_norm for x in temporal.as_of(store, *PY, "2026-01-20")] == ["3.11"]
    assert [x.value_norm for x in temporal.during(store, *PY, "2026-01-01", "2026-02-01")] == ["3.10", "3.11"]


def test_r5_before_everything_has_no_predecessor(eng, store):
    old, _ = py_timeline(eng)
    out = eng.ingest(claim("Python 3.9", source="eng-wiki", date="2025-06-01"), "2026-04-10")
    assert (out.rule, out.refs) == ("R5-out-of-order", {"precedes": old})
    f = get(store, out.new_fact_id)
    assert (f.status, f.valid_from, f.valid_to) == ("HISTORICAL", "2025-06-01", "2025-11-01")
    assert get(store, old).valid_from == "2025-11-01"


def test_r5_runs_before_r6_weak_source_can_fill_history(eng, store):
    old, new = py_timeline(eng)
    out = eng.ingest(claim("3.11", source="slack-random", date="2026-01-15"), "2026-04-10")
    assert out.rule == "R5-out-of-order"


def test_r5_superset_out_of_order_is_still_r5(eng, store):
    eng.ingest(claim("Postgres", subject="b", attribute="database"), "2025-11-05")
    eng.ingest(claim("MySQL", subject="b", attribute="database", date="2026-01-01"), "2026-01-01")
    out = eng.ingest(claim("Postgres 15", subject="b", attribute="database", date="2025-12-01"), "2026-02-01")
    assert (out.action, out.rule) == ("COEXIST", "R5-out-of-order")


# -- R6 -------------------------------------------------------------------------

def test_r6_trust_gap_stores_disputed_and_keeps_active(eng, store, hooks):
    old, new = py_timeline(eng)
    hooks.propagated.clear()
    out = eng.ingest(claim("python 3.8", source="slack-random"), "2026-04-20")
    assert (out.action, out.rule, out.new_status, out.refs) == \
        ("REJECT", "R6-trust-gap", "DISPUTED", {"contradicts": new})
    f = get(store, out.new_fact_id)
    assert (f.value_norm, f.valid_from, f.valid_to, f.confidence) == ("3.8", "2026-04-20", None, 0.4)
    a = get(store, new)
    assert (a.status, a.valid_to) == ("ACTIVE", None)
    assert (f.id, new, "CONTRADICTS") in [(l.from_fact, l.to_fact, l.type) for l in store.links()]
    assert hooks.propagated == []
    assert [x.value_norm for x in temporal.as_of(store, *PY, "2026-05-01")] == ["3.12"]


def test_r6_boundary_exact_gap_is_not_disputed(eng, store):
    eng.ingest(claim("Python 3.10"), "2025-11-01")                      # confidence 0.9
    out = eng.ingest(claim("Python 3.11", source="doc-60"), "2025-12-01")  # 0.6 == 0.9 - 0.3
    assert out.rule == "R7-replace"



def test_r6_just_below_the_line_is_disputed(eng, store):
    store.add_source("doc-59", "document", 0.59)
    eng.ingest(claim("Python 3.10"), "2025-11-01")
    out = eng.ingest(claim("Python 3.11", source="doc-59"), "2025-12-01")   # 0.59 < 0.9 - 0.3
    assert (out.rule, out.new_status) == ("R6-trust-gap", "DISPUTED")


def test_r7_closes_the_old_fact_at_the_effective_date_not_when_it_was_learned(eng, store):
    a = eng.ingest(claim("Python 3.10"), "2025-11-01").new_fact_id
    out = eng.ingest(claim("Python 3.12", source="migration-notice", date="2026-02-01"), "2026-03-01")
    assert out.rule == "R7-replace"
    assert get(store, a).valid_to == "2026-02-01" == get(store, out.new_fact_id).valid_from


def test_r1_prefers_the_fact_covering_the_date_over_the_active_one(eng, store):
    # 3.10 -> 3.12 -> 3.10 again: a 3.10 claim dated in the first period corroborates the first fact
    first = eng.ingest(claim("Python 3.10"), "2025-11-01").new_fact_id
    eng.ingest(claim("Python 3.12", source="migration-notice", date="2026-03-01"), "2026-03-01")
    again = eng.ingest(claim("Python 3.10", source="migration-notice", date="2026-04-01"), "2026-04-01").new_fact_id
    out = eng.ingest(claim("3.10", source="monitoring-agent", date="2025-12-01"), "2026-04-12")
    assert out.refs == {"corroborates": first}
    out = eng.ingest(claim("3.10", source="eng-wiki"), "2026-04-13")          # no date: now
    assert out.refs == {"corroborates": again}


def test_r1_prefers_an_undisputed_fact_over_a_disputed_one(eng, store):
    eng.ingest(claim("Python 3.10"), "2026-01-01")
    eng.ingest(claim("Python 3.10", source="migration-notice"), "2026-01-02")          # 0.99
    disputed = eng.ingest(claim("3.8", source="slack-random"), "2026-02-01").new_fact_id
    eng.ingest(claim("3.12", source="migration-notice", date="2026-03-01"), "2026-03-01")
    hist = eng.ingest(claim("3.8", source="eng-wiki", date="2026-01-15"), "2026-04-01")
    assert hist.rule == "R5-out-of-order"                                   # 3.8 [01-15, 03-01)
    out = eng.ingest(claim("3.8", source="monitoring-agent", date="2026-02-15"), "2026-04-02")
    assert out.refs == {"corroborates": hist.new_fact_id}
    assert get(store, disputed).status == "DISPUTED"

def test_r6_uses_corroborated_confidence(eng, store):
    eng.ingest(claim("Python 3.10", source="team-lead"), "2025-11-01")   # 0.7: 0.4 is not < 0.4
    out = eng.ingest(claim("3.11", source="slack-random"), "2025-11-02")
    assert out.rule == "R7-replace"
    eng.ingest(claim("3.11", source="lead-2"), "2025-11-03")             # now 1 - .6*.3 = 0.82
    out = eng.ingest(claim("3.13", source="slack-random", attribute="py"), "2025-11-04")
    assert out.rule == "R6-trust-gap"


# -- promotion (R1 on a DISPUTED fact) -----------------------------------------------

def test_disputed_fact_is_promoted_once_it_passes_the_trust_gap(eng, store, hooks):
    # R1 re-checks R6: promote once confidence(disputed) >= confidence(active) - 0.3
    _, new = py_timeline(eng)
    eng.ingest(claim("3.12", source="ops-runbook"), "2026-03-05")      # 3.12 at 0.99: gap line 0.69
    store.add_source("chat-2", "chat", 0.4)
    disputed = eng.ingest(claim("3.8", source="slack-random"), "2026-04-20").new_fact_id
    hooks.propagated.clear()
    out = eng.ingest(claim("3.8", source="chat-2"), "2026-04-21")      # 0.64 < 0.69
    assert out.rule == "R1-duplicate" and "promoted" not in out.refs
    assert get(store, disputed).status == "DISPUTED" and hooks.propagated == []
    out = eng.ingest(claim("3.8", source="team-lead"), "2026-04-22")   # 0.892 >= 0.69
    assert (out.action, out.rule, out.refs) == ("REJECT", "R1-duplicate",
                                                {"corroborates": disputed, "promoted": disputed})
    d, a = get(store, disputed), get(store, new)
    assert (d.status, d.valid_from, d.valid_to) == ("ACTIVE", "2026-04-20", None)
    assert (a.status, a.valid_to) == ("HISTORICAL", "2026-04-20")
    assert (disputed, new, "SUPERSEDES") in [(l.from_fact, l.to_fact, l.type) for l in store.links()]
    assert hooks.propagated == [(new, disputed, "3.12", "3.8", "2026-04-22")]
    assert out.stale == (999,)
    assert len(store.slot_facts(*PY, ["ACTIVE"])) == 1


def test_promotion_boundary_is_the_r6_boundary(eng, store):
    # 0.9 active; disputed reaches exactly 0.6 = 0.9 - 0.3: R6 would not dispute it, so promote
    py_timeline(eng)
    store.add_source("chat-a", "chat", 0.2)
    store.add_source("chat-b", "chat", 0.5)
    disputed = eng.ingest(claim("3.8", source="chat-a"), "2026-04-20").new_fact_id
    out = eng.ingest(claim("3.8", source="chat-b"), "2026-04-21")      # 1 - .8*.5 = 0.6
    assert out.refs.get("promoted") == disputed


def test_a_weak_dispute_never_blocks_a_source_that_would_replace_alone(eng, store):
    # monotonicity: team-lead alone (0.7 >= 0.9 - 0.3) replaces 3.12, so slack + team-lead must too
    _, new = py_timeline(eng)
    disputed = eng.ingest(claim("3.8", source="slack-random"), "2026-04-20").new_fact_id
    out = eng.ingest(claim("3.8", source="team-lead"), "2026-04-21")
    assert out.refs.get("promoted") == disputed
    assert [f.value for f in store.slot_facts(*PY, ["ACTIVE"])] == ["3.8"]
    assert get(store, new).status == "HISTORICAL"


def test_promotion_of_a_disputed_fact_older_than_the_active_one_goes_into_the_gap(eng, store):
    _, new = py_timeline(eng)
    disputed = eng.ingest(claim("3.8", source="slack-random"), "2026-04-20").new_fact_id
    newest = eng.ingest(claim("3.13", source="migration-notice", date="2026-05-01"), "2026-05-01").new_fact_id
    out = eng.ingest(claim("3.8", source="team-lead"), "2026-05-02")  # 0.82 >= 0.9 - 0.3 of 3.12
    assert out.refs.get("promoted") == disputed
    d = get(store, disputed)
    assert (d.status, d.valid_from, d.valid_to) == ("HISTORICAL", "2026-04-20", "2026-05-01")
    assert get(store, new).valid_to == "2026-04-20"
    assert get(store, newest).status == "ACTIVE"


# -- LLM gray zone ------------------------------------------------------------------

def llm_eng(store, fake_llm, hooks):
    return Engine(store, llm=fake_llm, hooks=hooks)


def test_llm_not_consulted_outside_gray_zone(store, fake_llm, hooks):
    eng = llm_eng(store, fake_llm, hooks)
    eng.ingest(claim("Postgres", subject="b", attribute="database"), "2025-11-01")       # R2
    eng.ingest(claim("Postgres 15", subject="b", attribute="database"), "2025-11-02")    # R4-superset
    eng.ingest(claim("postgres 15", source="eng-wiki", subject="b", attribute="db"), "2025-11-03")  # R1
    assert fake_llm.prompts == []


def test_llm_coexist_in_single_slot(store, fake_llm, hooks):
    fake_llm.when("NEW: Python 3.11", {"action": "COEXIST", "reason": "side by side"})
    eng = llm_eng(store, fake_llm, hooks)
    a = eng.ingest(claim("Python 3.10"), "2025-11-01")
    out = eng.ingest(claim("Python 3.11"), "2025-12-01")
    assert (out.action, out.rule, out.used_llm, out.new_status) == ("COEXIST", "R4-llm", True, "ACTIVE")
    assert get(store, a.new_fact_id).status == "ACTIVE" and "side by side" in out.reason
    assert store.decisions()[-1].used_llm is True



def test_llm_coexist_cannot_get_past_the_trust_gap(store, fake_llm, hooks):
    # "the LLM can never override a trust gap": COEXIST would put a 0.4 claim in active memory
    fake_llm.when("NEW: Python 3.8", {"action": "COEXIST", "reason": "both"})
    eng = llm_eng(store, fake_llm, hooks)
    a = eng.ingest(claim("Python 3.10"), "2025-11-01")
    out = eng.ingest(claim("Python 3.8", source="slack-random"), "2025-12-01")
    assert (out.action, out.rule, out.new_status, out.used_llm) == ("REJECT", "R6-trust-gap", "DISPUTED", True)
    assert [f.id for f in store.slot_facts(*PY, ["ACTIVE"])] == [a.new_fact_id]

def test_llm_modify_uses_merged_value(store, fake_llm, hooks):
    fake_llm.when("NEW: PG", {"action": "MODIFY", "reason": "abbrev", "merged_value": "PostgreSQL 15"})
    eng = llm_eng(store, fake_llm, hooks)
    a = eng.ingest(claim("PostgreSQL", subject="b", attribute="database"), "2025-11-01")
    out = eng.ingest(claim("PG 15", subject="b", attribute="database"), "2025-12-01")
    assert (out.action, out.rule, out.refs) == ("MODIFY", "R4-llm", {"refines": a.new_fact_id})
    f = get(store, out.new_fact_id)
    assert (f.value, f.value_norm) == ("PostgreSQL 15", "postgresql 15")
    assert hooks.propagated == []


def test_llm_invalid_action_falls_back_to_replace(store, fake_llm, hooks):
    fake_llm.when("NEW:", {"action": "DELETE"})
    eng = llm_eng(store, fake_llm, hooks)
    eng.ingest(claim("Python 3.10"), "2025-11-01")
    out = eng.ingest(claim("Python 3.11"), "2025-12-01")
    assert (out.action, out.rule, out.used_llm) == ("REPLACE", "R4-llm", True)


def test_llm_error_falls_back_to_rule_and_is_logged(store, hooks):
    class Broken:
        available = True
        def call_json(self, prompt):
            raise LLMError("malformed twice")
    eng = Engine(store, llm=Broken(), hooks=hooks)
    eng.ingest(claim("Python 3.10"), "2025-11-01")
    out = eng.ingest(claim("Python 3.11"), "2025-12-01")
    assert (out.action, out.rule, out.used_llm) == ("REPLACE", "R7-replace", True)
    assert "llm-fallback" in out.outcome and "llm-fallback" in store.decisions()[-1].outcome


def test_llm_unavailable_is_plain_rule_fallback(store, fake_llm, hooks):
    eng = llm_eng(store, fake_llm, hooks)                     # no scripted answers
    eng.ingest(claim("Python 3.10"), "2025-11-01")
    out = eng.ingest(claim("Python 3.11"), "2025-12-01")
    assert (out.rule, out.used_llm) == ("R7-replace", False) and len(fake_llm.prompts) == 1


def test_llm_cannot_override_trust_gap_or_time_order(store, fake_llm, hooks):
    fake_llm.when("NEW:", {"action": "REPLACE", "reason": "newer"})
    eng = llm_eng(store, fake_llm, hooks)
    old, new = py_timeline(eng)
    assert eng.ingest(claim("python 3.8", source="slack-random"), "2026-04-20").rule == "R6-trust-gap"
    out = eng.ingest(claim("3.11", source="eng-wiki", date="2026-01-15"), "2026-04-21")
    assert out.rule == "R5-out-of-order" and out.used_llm is True
    assert get(store, new).status == "ACTIVE"


# -- attribute matching (§6.2) -----------------------------------------------------

def test_fuzzy_attribute_same_band_joins_existing_slot(eng, store):
    a = eng.ingest(claim("8", subject="box", attribute="cpu_cores"), "2025-11-01")
    out = eng.ingest(claim("8", source="eng-wiki", subject="box", attribute="cpu core"), "2025-11-02")
    assert (out.rule, out.refs) == ("R1-duplicate", {"corroborates": a.new_fact_id})


def test_fuzzy_attribute_gray_band_new_without_llm_same_with_llm(store, fake_llm, hooks):
    eng = Engine(store, hooks=hooks)
    eng.ingest(claim("16", subject="box", attribute="memory_gb"), "2025-11-01")
    out = eng.ingest(claim("16", source="eng-wiki", subject="box", attribute="mem_gb"), "2025-11-02")
    assert out.rule == "R2-empty-slot"
    assert get(store, out.new_fact_id).attribute == "mem_gb"
    fake_llm.when('A: mem_gb   B: memory_gb', {"same": True})
    eng = Engine(store, llm=fake_llm, hooks=hooks)
    out = eng.ingest(claim("16", source="eng-wiki", subject="box", attribute="Mem GB"), "2025-11-03")
    # mem_gb now exists verbatim, so it is matched as "same" before any LLM call
    assert out.rule == "R1-duplicate" and fake_llm.prompts == []
    eng.ingest(claim("x", subject="box2", attribute="memory_gb"), "2025-11-01")
    out = eng.ingest(claim("x", source="eng-wiki", subject="box2", attribute="mem_gb"), "2025-11-02")
    assert out.rule == "R1-duplicate" and out.used_llm is True


# -- hooks, validation, atomicity ---------------------------------------------------

def test_dependencies_are_normalized_and_passed_to_hook(eng, store, hooks):
    out = eng.ingest(claim("3.10", source="eng-wiki", subject="billing-api", attribute="python_wheel_target",
                           depends_on=({"subject": "Prod Server 1", "attribute": "py version", "context": None},)),
                     "2025-11-03")
    assert hooks.captured == [(out.new_fact_id, [("prod-server-1", "python_version", "global")], "2025-11-03")]


def test_one_decision_row_per_ingest(eng, store):
    py_timeline(eng)
    eng.ingest(claim("3.12", attribute="python"), "2026-03-02")
    eng.ingest(claim("3.8", source="slack-random"), "2026-03-03")
    assert [d.rule for d in store.decisions()] == ["R2-empty-slot", "R7-replace", "R1-duplicate", "R6-trust-gap"]


@pytest.mark.parametrize("bad", [
    dict(source="nobody"), dict(date="2026-1-5"), dict(value="  "),
])
def test_invalid_claims_raise_and_write_nothing(eng, store, bad):
    kw = dict(value="3.10")
    kw.update(bad)
    with pytest.raises(ValueError):
        eng.ingest(claim(**kw), "2025-11-01")
    with pytest.raises(ValueError):
        eng.ingest(claim("3.10"), "Nov 1")
    assert store.all_facts() == [] and store.decisions() == []


def test_ingest_is_atomic_when_a_hook_fails(store):
    class Boom(Hooks):
        def propagate(self, store, old, new, now):
            raise RuntimeError("deps failed")
    eng = Engine(store, hooks=Boom())
    a = eng.ingest(claim("Python 3.10"), "2025-11-01").new_fact_id
    with pytest.raises(RuntimeError):
        eng.ingest(claim("Python 3.12", source="migration-notice"), "2026-03-01")
    assert [(f.id, f.status, f.valid_to) for f in store.all_facts()] == [(a, "ACTIVE", None)]
    assert len(store.decisions()) == 1 and store.links() == []


def test_same_day_replace_leaves_empty_interval_that_matches_nothing(eng, store):
    a = eng.ingest(claim("Python 3.10", date="2026-01-01"), "2026-01-01").new_fact_id
    out = eng.ingest(claim("Python 3.11", source="migration-notice", date="2026-01-01"), "2026-01-01")
    assert out.rule == "R7-replace"
    assert (get(store, a).valid_from, get(store, a).valid_to) == ("2026-01-01", "2026-01-01")
    assert [f.value_norm for f in temporal.as_of(store, *PY, "2026-01-01")] == ["3.11"]
    assert [f.value_norm for f in temporal.during(store, *PY, "2026-01-01", "2026-02-01")] == ["3.11"]
