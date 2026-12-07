"""Consistency checks for the scripted demo dataset.

The dataset is the spec the engine is built against, so these tests verify the
spec itself: references, dates, intervals, confidence arithmetic, and that every
question's expected answer follows from the expected final state.
"""
import json
import math
import re
from collections import defaultdict
from pathlib import Path

import pytest

DATA = Path(__file__).resolve().parent.parent / "data"
FACTS = json.loads((DATA / "demo_facts.json").read_text())
QUESTIONS = json.loads((DATA / "demo_questions.json").read_text())

RECORDS = FACTS["records"]
FINAL = FACTS["final_state"]
TRUST = {s["name"]: s["trust"] for s in FACTS["sources"]}
ATTRS = FACTS["attributes"]

RULE_ACTION = {
    "R1-duplicate": "REJECT",
    "R2-empty-slot": "ADD",
    "R2-other-context": "COEXIST",
    "R3-multi-valued": "COEXIST",
    "R4-superset": "MODIFY",
    "R5-out-of-order": "COEXIST",
    "R6-trust-gap": "REJECT",
    "R7-replace": "REPLACE",
}
INTENTS = {"CURRENT", "AS_OF", "HISTORY", "STALE", "DISPUTED", "SOURCES"}


# --- spec helpers (normalize.py must implement the same behaviour) ---------

def key(s):
    return re.sub(r"[\s\-]+", "_", s.strip().lower())


ALIAS = {key(a): name for name, spec in ATTRS.items() for a in spec["aliases"]}


def norm_attribute(a):
    k = key(a)
    return k if k in ATTRS else ALIAS.get(k, k)


def norm_value(value, attribute):
    v = " ".join(value.strip().lower().split())
    if ATTRS[attribute]["value_type"] == "version":
        m = re.search(r"\d+(?:\.\d+)*", v)
        v = m.group(0)
        while v.endswith(".0") and v.count(".") > 1:
            v = v[:-2]
    return v


def slot_of(rec):
    f = rec["fact"]
    return [f["subject"], norm_attribute(f["attribute"]), f["context"] or "global"]


def noisy_or(sources):
    return 1 - math.prod(1 - TRUST[s] for s in sources)


def by_id():
    return {r["id"]: r for r in RECORDS}


# --- records ---------------------------------------------------------------

def test_record_ids_sequential_and_unique():
    assert [r["id"] for r in RECORDS] == [f"r{i:02d}" for i in range(1, len(RECORDS) + 1)]


def test_observed_at_non_decreasing():
    dates = [r["observed_at"] for r in RECORDS]
    assert dates == sorted(dates)


def test_sources_known():
    for r in RECORDS:
        assert r["source"] in TRUST, r["id"]


def test_every_rule_exercised_and_action_matches_rule():
    seen = set()
    for r in RECORDS:
        e = r["expected"]
        assert e["rule"] in RULE_ACTION, r["id"]
        assert e["action"] == RULE_ACTION[e["rule"]], r["id"]
        seen.add(e["rule"])
    assert seen == set(RULE_ACTION)


def test_attributes_resolve_to_registry():
    for r in RECORDS:
        assert norm_attribute(r["fact"]["attribute"]) in ATTRS, r["id"]


def test_references_point_to_earlier_fact_creating_records():
    ids = by_id()
    order = {r["id"]: i for i, r in enumerate(RECORDS)}
    for r in RECORDS:
        e = r["expected"]
        refs = [e[k] for k in ("refines", "supersedes", "corroborates", "contradicts", "truncates", "precedes") if k in e]
        refs += e.get("stale", [])
        for ref in refs:
            assert order[ref] < order[r["id"]], (r["id"], ref)
            assert ids[ref]["expected"]["new_fact_status"] is not None, (r["id"], ref)
            assert slot_of(ids[ref])[:2] == slot_of(r)[:2] or ref in e.get("stale", []), (r["id"], ref)


# --- final state -----------------------------------------------------------

def test_final_state_covers_exactly_fact_creating_records():
    creating = {r["id"] for r in RECORDS if r["expected"]["new_fact_status"] is not None}
    assert set(FINAL) == creating


def test_final_slot_value_and_valid_from_follow_from_record():
    ids = by_id()
    for fid, st in FINAL.items():
        r = ids[fid]
        assert st["slot"] == slot_of(r), fid
        assert st["value_norm"] == norm_value(r["fact"]["value"], st["slot"][1]), fid
        assert st["valid_from"] == (r["fact"]["effective_date"] or r["observed_at"]), fid


def test_corroborating_values_normalize_to_target_value():
    ids = by_id()
    for r in RECORDS:
        target = r["expected"].get("corroborates")
        if target:
            attr = norm_attribute(r["fact"]["attribute"])
            assert norm_value(r["fact"]["value"], attr) == FINAL[target]["value_norm"], r["id"]
            assert slot_of(r) == FINAL[target]["slot"], r["id"]


def test_final_sources_are_origin_plus_distinct_corroborators():
    expected = {fid: [by_id()[fid]["source"]] for fid in FINAL}
    for r in RECORDS:
        t = r["expected"].get("corroborates")
        if t and r["source"] not in expected[t]:
            expected[t].append(r["source"])
    for fid, st in FINAL.items():
        assert sorted(st["sources"]) == sorted(expected[fid]), fid


def test_confidence_is_noisy_or_of_sources():
    for fid, st in FINAL.items():
        assert st["confidence"] == pytest.approx(noisy_or(st["sources"]), abs=1e-9), fid


def test_intervals_consistent_per_slot():
    slots = defaultdict(list)
    for fid, st in FINAL.items():
        if st["status"] != "DISPUTED":
            slots[tuple(st["slot"])].append((fid, st))
    for slot, facts in slots.items():
        facts.sort(key=lambda x: x[1]["valid_from"])
        for fid, st in facts:
            if st["status"] == "ACTIVE":
                assert st["valid_to"] is None, fid
            else:
                assert st["status"] == "HISTORICAL" and st["valid_to"] > st["valid_from"], fid
        if ATTRS[slot[1]]["cardinality"] == "single":
            assert sum(st["status"] == "ACTIVE" for _, st in facts) <= 1, slot
            for (a, sa), (b, sb) in zip(facts, facts[1:]):
                assert sa["valid_to"] == sb["valid_from"], (slot, a, b)


def test_stale_flags_match_replace_expectations():
    flagged = {f for r in RECORDS for f in r["expected"].get("stale", [])}
    assert flagged == {fid for fid, st in FINAL.items() if st["stale"]}
    for dep in FACTS["final_dependencies"]:
        assert FINAL[dep["fact"]]["stale"]
        current = [st for st in FINAL.values()
                   if st["slot"] == [dep["dep_subject"], dep["dep_attribute"], dep["dep_context"]]
                   and st["status"] == "ACTIVE"]
        assert len(current) == 1 and current[0]["value_norm"] != dep["assumed_value"]


def test_links_match_record_expectations():
    exp = set()
    for r in RECORDS:
        e = r["expected"]
        for k, t in (("refines", "REFINES"), ("supersedes", "SUPERSEDES"), ("contradicts", "CONTRADICTS"),
                     ("precedes", "PRECEDES")):
            if k in e:
                exp.add((r["id"], e[k], t))
    assert exp == {(l["from"], l["to"], l["type"]) for l in FACTS["final_links"]}


# --- questions: an oracle over final_state must satisfy expected/forbidden --

def overlaps(st, start, end):
    return st["valid_from"] < end and (st["valid_to"] is None or st["valid_to"] > start)


def oracle(p):
    """Return answer text derived only from final_state (mirrors retrieval.py's spec)."""
    in_slot = [st for st in FINAL.values()
               if p["subject"] in (None, st["slot"][0])
               and p["attribute"] in (None, st["slot"][1])
               and p["context"] in (None, st["slot"][2])]
    i = p["intent"]
    if i == "CURRENT":
        hits = [st for st in in_slot if st["status"] == "ACTIVE"]
        return "; ".join(f"{st['slot'][2]}: {st['value_norm']}" for st in hits)
    if i == "AS_OF":
        start, end = p["range"] or (p["date"], p["date"] + "~")
        hits = [st for st in in_slot if st["status"] != "DISPUTED" and overlaps(st, start, end)]
        return "; ".join(st["value_norm"] for st in hits)
    if i == "HISTORY":
        return " -> ".join(st["value_norm"] for st in sorted(in_slot, key=lambda s: s["valid_from"])
                           if st["status"] != "DISPUTED")
    if i == "STALE":
        return "; ".join(f"{st['slot'][0]}.{st['slot'][1]} = {st['value_norm']}" for st in in_slot if st["stale"])
    if i == "DISPUTED":
        return "; ".join(f"{st['slot'][0]}.{st['slot'][1]} = {st['value_norm']} (from {', '.join(st['sources'])})"
                         for st in in_slot if st["status"] == "DISPUTED")
    if i == "SOURCES":
        return ", ".join(s for st in in_slot if st["status"] == "ACTIVE" for s in st["sources"])
    raise AssertionError(i)


def contains(text, needle):
    # token boundary: no word char on either side, and no ".digit" continuation (so "3.1" != "3.10")
    return re.search(rf"(?<!\w)(?<!\d\.){re.escape(needle.lower())}(?!\w|\.\d)", text.lower()) is not None


@pytest.mark.parametrize("q", QUESTIONS["questions"], ids=lambda q: q["id"])
def test_question_answerable_from_final_state(q):
    p = q["expected_parse"]
    assert p["intent"] in INTENTS
    answer = oracle(p)
    for e in q["expected"]:
        assert contains(answer, e), (q["id"], e, answer)
    for f in q["forbidden"]:
        assert not contains(answer, f), (q["id"], f, answer)


def test_boundary_matcher():
    assert contains("3.10", "3.10") and not contains("3.10", "3.1")
    assert not contains("3.12", "3.1") and contains("python 3.8 now", "3.8")
