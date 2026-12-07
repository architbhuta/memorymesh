"""Scripted demo: ingest data/demo_facts.json in order and compare with its expectations.

Used by scripts/run_demo.py (--check), the UI step-through and the golden test.

The dataset names facts by the record that created them (r01, r09, ...). The engine uses
integer ids; `DemoRun.rid` maps them back so every comparison is in dataset terms.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

from . import config
from .engine import Claim, Engine, Hooks, Outcome
from .store import Store

DEMO_FACTS = config.DATA_DIR / "demo_facts.json"
ROLES = ("refines", "supersedes", "contradicts", "corroborates", "truncates", "precedes", "promoted")

# Checks that depend on dependency capture/propagation (deps.py).
DEPS = "deps"
CORE = "core"


def load(path: Path | str = DEMO_FACTS) -> dict:
    return json.loads(Path(path).read_text())


@dataclass(frozen=True)
class Mismatch:
    where: str          # "r09", "final r03", "links", "dependencies", "facts"
    what: str           # which field
    expected: object
    actual: object
    category: str = CORE

    def __str__(self) -> str:
        tag = f" [{self.category}]" if self.category != CORE else ""
        return f"{self.where}: {self.what} expected {self.expected!r}, got {self.actual!r}{tag}"


@dataclass
class DemoRun:
    data: dict
    store: Store
    engine: Engine
    steps: list[tuple[dict, Outcome]] = field(default_factory=list)
    fact_of: dict[str, int] = field(default_factory=dict)      # record id -> fact id

    def rid(self, fact_id: int | None) -> str | None:
        if fact_id is None:
            return None
        for r, f in self.fact_of.items():
            if f == fact_id:
                return r
        return f"#{fact_id}"

    @property
    def pending(self) -> list[dict]:
        done = {rec["id"] for rec, _ in self.steps}
        return [r for r in self.data["records"] if r["id"] not in done]

    def step(self) -> tuple[dict, Outcome] | None:
        """Ingest the next record (the UI's "Next step"). None when all are done."""
        if not self.pending:
            return None
        rec = self.pending[0]
        out = self.engine.ingest(Claim.from_record(rec), now=rec["observed_at"])
        if out.new_fact_id is not None:
            self.fact_of[rec["id"]] = out.new_fact_id
        self.steps.append((rec, out))
        return rec, out

    def run_all(self) -> "DemoRun":
        while self.step() is not None:
            pass
        return self


def start(data: dict | None = None, store: Store | None = None, hooks: Hooks | None = None,
          llm=None) -> DemoRun:
    """Fresh run: register the dataset's sources (with their trust) and build an engine."""
    data = load() if data is None else data
    store = store or Store()
    for s in data["sources"]:
        store.add_source(s["name"], s["kind"], s["trust"])
    engine = Engine(store, llm=llm, hooks=hooks, attributes=data.get("attributes"))
    return DemoRun(data=data, store=store, engine=engine)


def run(data: dict | None = None, **kw) -> DemoRun:
    return start(data, **kw).run_all()


# -- comparison ---------------------------------------------------------------------

def check(dr: DemoRun) -> list[Mismatch]:
    """Every difference between the run and the dataset's expectations (empty = pass)."""
    out: list[Mismatch] = []
    out += _check_decisions(dr)
    out += _check_final_state(dr)
    out += _check_links(dr)
    out += _check_dependencies(dr)
    return out


def _check_decisions(dr: DemoRun) -> list[Mismatch]:
    out = []
    for rec, o in dr.steps:
        e, rid = rec["expected"], rec["id"]
        for what, exp, act in (("action", e["action"], o.action), ("rule", e["rule"], o.rule),
                               ("new fact status", e["new_fact_status"], o.new_status)):
            if exp != act:
                out.append(Mismatch(rid, what, exp, act))
        for role in ROLES:
            exp, act = e.get(role), dr.rid(o.refs.get(role))
            if exp != act:
                out.append(Mismatch(rid, role, exp, act))
        exp_stale, act_stale = sorted(e.get("stale", [])), sorted(dr.rid(f) for f in o.stale)
        if exp_stale != act_stale:
            out.append(Mismatch(rid, "stale", exp_stale, act_stale, DEPS))
        if "assumed_value" in e:
            act = [d.assumed_value for d in dr.store.dependencies_of(o.new_fact_id)] if o.new_fact_id else []
            if act != [e["assumed_value"]]:
                out.append(Mismatch(rid, "assumed_value", [e["assumed_value"]], act, DEPS))
    return out


def _check_final_state(dr: DemoRun) -> list[Mismatch]:
    out = []
    final = dr.data["final_state"]
    stored = {f.id: f for f in dr.store.all_facts()}
    exp_ids, act_ids = set(final), {dr.rid(fid) for fid in stored}
    if exp_ids != act_ids:
        out.append(Mismatch("facts", "fact set", sorted(exp_ids), sorted(act_ids)))
    for rid, st in final.items():
        fid = dr.fact_of.get(rid)
        f = stored.get(fid)
        if f is None:
            continue
        where = f"final {rid}"
        sources = sorted(fs.source_name for fs in dr.store.fact_sources(f.id))
        for what, exp, act in (("slot", st["slot"], list(f.slot)), ("value_norm", st["value_norm"], f.value_norm),
                               ("status", st["status"], f.status), ("valid_from", st["valid_from"], f.valid_from),
                               ("valid_to", st["valid_to"], f.valid_to), ("sources", sorted(st["sources"]), sources)):
            if exp != act:
                out.append(Mismatch(where, what, exp, act))
        if not math.isclose(st["confidence"], f.confidence, abs_tol=1e-9):
            out.append(Mismatch(where, "confidence", st["confidence"], f.confidence))
        if st["stale"] != f.is_stale:
            out.append(Mismatch(where, "stale", st["stale"], f.is_stale, DEPS))
        for needle in st.get("stale_reason_contains", []):
            if needle not in (f.stale_reason or ""):
                out.append(Mismatch(where, "stale_reason contains", needle, f.stale_reason, DEPS))
    return out


def _check_links(dr: DemoRun) -> list[Mismatch]:
    exp = {(l["from"], l["to"], l["type"]) for l in dr.data["final_links"]}
    act = {(dr.rid(l.from_fact), dr.rid(l.to_fact), l.type) for l in dr.store.links()}
    out = [Mismatch("links", "missing", sorted(exp - act), None)] if exp - act else []
    if act - exp:
        out.append(Mismatch("links", "unexpected", None, sorted(act - exp)))
    return out


def _check_dependencies(dr: DemoRun) -> list[Mismatch]:
    exp = {(d["fact"], d["dep_subject"], d["dep_attribute"], d["dep_context"], d["assumed_value"])
           for d in dr.data["final_dependencies"]}
    act = {(dr.rid(d.fact_id), d.dep_subject, d.dep_attribute, d.dep_context, d.assumed_value)
           for d in dr.store.all_dependencies()}
    return [] if exp == act else [Mismatch("dependencies", "rows", sorted(exp), sorted(act), DEPS)]


# -- display --------------------------------------------------------------------------

def describe(dr: DemoRun, rec: dict, o: Outcome) -> str:
    """One line per step, e.g. 'r09 2026-03-01 REPLACE R7-replace -> ACTIVE  supersedes r01'."""
    refs = "  ".join(f"{role} {dr.rid(fid)}" for role, fid in o.refs.items())
    stale = f"  stale {', '.join(dr.rid(f) for f in o.stale)}" if o.stale else ""
    status = o.new_status or "-"
    llm = "  [LLM]" if o.used_llm else ""
    return (f"{rec['id']} {rec['observed_at']} {o.action:<8}{o.rule:<17}-> {status:<11}"
            f"{refs}{stale}{llm}")
