"""What the Streamlit UI shows, as plain data (PLAN.md §9). app.py only lays it out.

Everything here is pure over a Store (no Streamlit, no wall clock), so the UI's logic is
tested without a browser.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from . import extractor, provenance, retrieval
from .demo import ROLES
from .engine import Claim, Engine, Outcome
from .extractor import Extraction
from .query import ParsedQuery
from .retrieval import Answer
from .store import Store

ROLE_TEXT = {"refines": "Refines", "supersedes": "Supersedes", "contradicts": "Contradicts",
             "corroborates": "Corroborates", "truncates": "Truncates", "precedes": "Precedes",
             "promoted": "Promoted"}
ACTION_COLOR = {"ADD": "green", "COEXIST": "blue", "REPLACE": "orange", "MODIFY": "violet", "REJECT": "gray"}


def fact_label(store: Store, fact_id: int | None) -> str:
    f = store.get_fact(fact_id) if fact_id is not None else None
    return f"#{f.id} {f.value}" if f else ""


# -- slots and timeline ------------------------------------------------------------

def slot_options(store: Store) -> dict[str, dict[str, list[str]]]:
    out: dict[str, dict[str, list[str]]] = {}
    for s, a, c in store.slots():
        out.setdefault(s, {}).setdefault(a, []).append(c)
    return out


@dataclass(frozen=True)
class TimelineEntry:
    fact_id: int
    value: str
    interval: str
    status: str
    state: str                              # "active" | "historical" | "disputed"
    confidence: float
    sources: tuple[tuple[str, float], ...]  # (name, trust), the original source first
    notes: tuple[str, ...]                  # lineage: what this fact superseded, refined, ...
    stale_reason: str | None


def interval_text(valid_from: str, valid_to: str | None) -> str:
    return f"since {valid_from}" if valid_to is None else f"{valid_from} to {valid_to}"


def timeline_entries(store: Store, subject: str, attribute: str, context: str) -> list[TimelineEntry]:
    out = []
    for f in store.slot_facts(subject, attribute, context):
        out.append(TimelineEntry(
            f.id, f.value, interval_text(f.valid_from, f.valid_to), f.status, f.status.lower(),
            f.confidence, tuple((s.source_name, s.trust) for s in provenance.sources(store, f.id)),
            tuple(retrieval.lineage(store, f)), f.stale_reason))
    return out


# -- decision log and result cards -------------------------------------------------

def decision_rows(store: Store) -> list[dict]:
    return [{"#": i, "when": d.created_at, "action": d.action, "rule": d.rule, "reason": d.reason,
             "LLM": "yes" if d.used_llm else "no", "new fact": fact_label(store, d.new_fact_id),
             "existing fact": fact_label(store, d.existing_fact_id)}
            for i, d in enumerate(store.decisions(), start=1)]


@dataclass(frozen=True)
class Card:
    action: str
    rule: str
    reason: str
    color: str
    status: str                     # status of the new fact, "" when none was created
    affected: list[str]
    stale: list[str]
    used_llm: bool


def outcome_card(store: Store, out: Outcome) -> Card:
    color = ACTION_COLOR[out.action]
    if out.action == "REJECT":
        color = "red" if out.rule.startswith("R6") else "gray"
    affected = [f"{ROLE_TEXT[r]} {fact_label(store, out.refs[r])}" for r in ROLES if out.refs.get(r) is not None]
    stale = []
    for fid in out.stale:
        f = store.get_fact(fid)
        stale.append(f"#{f.id} {f.subject} {f.attribute}: {f.stale_reason}")
    return Card(out.action, out.rule, out.reason, color, out.new_status or "", affected, stale, out.used_llm)


def matches_expected(rec: dict, out: Outcome) -> bool:
    e = rec["expected"]
    return (e["action"], e["rule"], e["new_fact_status"]) == (out.action, out.rule, out.new_status)


def step_progress(run) -> tuple[int, int, dict | None]:
    """(records ingested, total records, the next record or None)."""
    pending = run.pending
    return len(run.steps), len(run.steps) + len(pending), pending[0] if pending else None


# -- ingest ------------------------------------------------------------------------

def ingest_claim(engine: Engine, claim: Claim, *, kind: str, now: str) -> Outcome:
    """Register the claim's source if it is new (an existing source keeps its trust), then decide."""
    engine.store.add_source(claim.source, kind)
    return engine.ingest(claim, now=now)


@dataclass(frozen=True)
class IngestResult:
    extraction: Extraction
    outcomes: tuple[Outcome, ...]


def ingest_text(engine: Engine, text: str, source: str, *, kind: str, now: str) -> IngestResult:
    ext = extractor.extract(text, source, now=now, llm=engine.llm,
                            known_subjects=engine.store.subjects())
    return IngestResult(ext, tuple(ingest_claim(engine, c, kind=kind, now=now) for c in ext.claims))


_DEP = re.compile(r"^\s*([^.\s,()]+)\.([^\s,()]+)(?:\s*\(([^)]+)\))?\s*$")


def parse_dependencies(text: str) -> tuple[dict, ...]:
    """"prod-server-1.python_version, db.engine (staging)" -> depends_on dicts."""
    out = []
    for part in filter(None, (p.strip() for p in text.split(","))):
        m = _DEP.match(part)
        if not m:
            raise ValueError(f"expected subject.attribute (optionally followed by (context)), got {part!r}")
        dep = {"subject": m.group(1), "attribute": m.group(2)}
        if m.group(3):
            dep["context"] = m.group(3).strip()
        out.append(dep)
    return tuple(out)


# -- ask ---------------------------------------------------------------------------

def supporting_facts(store: Store, answer: Answer) -> list[dict]:
    rows = []
    for fid in answer.fact_ids:
        f = store.get_fact(fid)
        rows.append({"fact": f"#{f.id}", "subject": f.subject, "attribute": f.attribute,
                     "context": f.context, "value": f.value, "status": f.status,
                     "interval": interval_text(f.valid_from, f.valid_to),
                     "confidence": f"{f.confidence:.4g}",
                     "sources": provenance.describe_sources(store, f.id),
                     "stale": f.stale_reason or ""})
    return rows


def parse_summary(q: ParsedQuery) -> dict:
    """How the question was understood: only the slots that were filled."""
    s = {"intent": q.intent, "subject": q.subject, "attribute": q.attribute, "context": q.context,
         "date": q.date, "range": f"{q.range[0]} to {q.range[1]}" if q.range else None}
    s = {k: v for k, v in s.items() if v}
    s["parser"] = "LLM" if q.mode == "llm" else "keyword rules"
    if q.fallback_reason:
        s["parser"] += f" ({q.fallback_reason})"
    return s
