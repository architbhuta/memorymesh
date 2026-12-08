"""Contradiction engine: slot lookup and decision rules R1..R7 (PLAN.md §6.2, §6.3).

    engine = Engine(store, llm=get_llm())
    out = engine.ingest(Claim(subject=..., attribute=..., value=..., source="ops-runbook"),
                        now="2026-03-01")
    out.action, out.rule, out.reason, out.refs

Rules run in order. R1..R3 end the decision. R4 only classifies the relation (REPLACE /
MODIFY / COEXIST) against the fact covering the new fact's date. R5..R7 then place the fact,
and the first one that matches wins. The LLM is consulted only in the R4 gray zone and for
gray-zone attribute names; R5 and R6 always run after it, so it can never overwrite newer
facts with older ones or override a trust gap.

Every ingest is one transaction and writes exactly one row to `decisions`.

Extension points (`Hooks`) for provenance.py and deps.py:
    confidence(store, fact_id) -> float          recomputed after every source attachment
    capture_dependencies(store, fact_id, keys, now)   new fact declared depends_on keys
    propagate(store, old, new, now) -> [fact_id]      after a REPLACE closes `old`; returns
                                                      the facts flagged stale
"""
from __future__ import annotations

from dataclasses import dataclass, field

from . import config, deps, provenance, temporal
from .llm import LLM, LLMError, LLMUnavailable
from .models import Fact
from .normalize import (cardinality, is_refinement, match_attribute, norm_attribute,
                        norm_context, norm_subject, norm_value)
from .store import Store

ACTIVE, HISTORICAL, DISPUTED = "ACTIVE", "HISTORICAL", "DISPUTED"
RELATIONS = ("REPLACE", "MODIFY", "COEXIST")
EPS = 1e-9   # float slack: 0.9 - 0.3 is 0.6000000000000001

RELATION_PROMPT = """Both facts describe the same subject and attribute. Is the NEW value a
REPLACE (old no longer true), MODIFY (refines/corrects old; give merged_value),
or COEXIST (both true at once)? Dates and trust are handled elsewhere; judge
only the meaning of the values. Return ONLY JSON:
{{"action":"REPLACE"|"MODIFY"|"COEXIST","reason":str,"merged_value":str|null}}
OLD: {old_value}   NEW: {new_value}   ATTRIBUTE: {attribute}"""

ATTRIBUTE_PROMPT = """Do these two attribute names of the subject "{subject}" mean the same
property? Return ONLY JSON: {{"same":true|false}}
A: {a}   B: {b}"""


# -- inputs and outputs -----------------------------------------------------------

@dataclass(frozen=True)
class Claim:
    """One structured fact as stated by one source (before normalization)."""
    subject: str
    attribute: str
    value: str
    source: str
    context: str | None = None
    effective_date: str | None = None
    raw_text: str = ""
    depends_on: tuple = ()      # ({"subject", "attribute", "context"?}, ...)

    @classmethod
    def from_record(cls, rec: dict) -> "Claim":
        """Build from a data/demo_facts.json record."""
        f = rec["fact"]
        return cls(subject=f["subject"], attribute=f["attribute"], value=f["value"],
                   source=rec["source"], context=f.get("context"),
                   effective_date=f.get("effective_date"), raw_text=rec.get("raw_text", ""),
                   depends_on=tuple(rec.get("depends_on") or ()))


@dataclass(frozen=True)
class Outcome:
    decision_id: int
    action: str                 # ADD / REPLACE / MODIFY / COEXIST / REJECT
    rule: str                   # e.g. "R6-trust-gap"
    outcome: str                # resulting state, e.g. "inserted HISTORICAL"
    reason: str
    used_llm: bool
    new_fact_id: int | None     # None for a pure corroboration
    new_status: str | None
    existing_fact_id: int | None
    # Facts this decision referenced, by role: supersedes / refines / contradicts /
    # corroborates / truncates / precedes / promoted.
    refs: dict = field(default_factory=dict)
    stale: tuple = ()           # fact ids flagged stale by propagation


class Hooks:
    """The real behaviour: confidence from provenance.py, dependency capture and staleness
    propagation from deps.py. Subclass and override to observe or stub them."""

    def confidence(self, store: Store, fact_id: int) -> float:
        return provenance.confidence(store, fact_id)

    def capture_dependencies(self, store: Store, fact_id: int,
                             keys: list[tuple[str, str, str]], now: str) -> None:
        deps.capture_dependencies(store, fact_id, keys, now)

    def propagate(self, store: Store, old: Fact, new: Fact, now: str) -> list[int]:
        return deps.propagate(store, old, new, now)


@dataclass
class _New:
    """A normalized claim being decided."""
    subject: str
    attribute: str
    context: str
    value: str
    value_norm: str
    raw_text: str
    valid_from: str
    observed_at: str
    source_id: int
    source_name: str
    trust: float
    depends_on: list

    @property
    def slot(self):
        return (self.subject, self.attribute, self.context)


def _fmt(c: float) -> str:
    return f"{c:.4g}"


# -- engine -----------------------------------------------------------------------

class Engine:
    def __init__(self, store: Store, llm: LLM | None = None, hooks: Hooks | None = None,
                 attributes: dict | None = None):
        self.store = store
        self.llm = llm
        self.hooks = hooks or Hooks()
        self.attributes = config.ATTRIBUTES if attributes is None else attributes
        self._used_llm = False
        self._llm_failed = False

    @property
    def llm_available(self) -> bool:
        return self.llm is not None and self.llm.available

    # -- public -------------------------------------------------------------------
    def ingest(self, claim: Claim, now: str) -> Outcome:
        temporal.check_date(now)
        if claim.effective_date is not None:
            temporal.check_date(claim.effective_date)
        src = self.store.get_source(claim.source)
        if src is None:
            raise ValueError(f"unknown source {claim.source!r}; register it with store.add_source")
        if not str(claim.value).strip():
            raise ValueError("claim value is empty")
        self._used_llm = self._llm_failed = False
        with self.store.transaction():
            n = self._normalize(claim, src, now)
            return self._decide(n)

    # -- normalization and slot lookup (§6.2) -----------------------------------------
    def _normalize(self, claim: Claim, src, now: str) -> _New:
        subject = norm_subject(claim.subject)
        attribute = self._resolve_attribute(subject, claim.attribute)
        deps = []
        for d in claim.depends_on:
            ds = norm_subject(d["subject"])
            deps.append((ds, self._resolve_attribute(ds, d["attribute"], ask=False),
                         norm_context(d.get("context"))))
        return _New(subject=subject, attribute=attribute, context=norm_context(claim.context),
                    value=claim.value.strip(), value_norm=norm_value(claim.value, attribute, self.attributes),
                    raw_text=claim.raw_text, valid_from=claim.effective_date or now, observed_at=now,
                    source_id=src.id, source_name=src.name, trust=src.trust, depends_on=deps)

    def _resolve_attribute(self, subject: str, raw: str, ask: bool = True) -> str:
        a = norm_attribute(raw, self.attributes)
        if a in self.attributes:
            return a
        kind, match = match_attribute(a, self.store.attributes_for_subject(subject))
        if kind == "same":
            return match
        if kind == "gray" and ask and self.llm_available:
            data = self._ask(ATTRIBUTE_PROMPT.format(subject=subject, a=a, b=match))
            if data is not None and data.get("same") is True:
                return match
        return a

    # -- the rules (§6.3) -------------------------------------------------------------
    def _decide(self, n: _New) -> Outcome:
        slot = self.store.slot_facts(*n.slot)

        # R1 duplicate: same value already known for this date (or currently ACTIVE).
        dup = self._find_duplicate(slot, n)
        if dup is not None:
            return self._corroborate(dup, n)

        # R2 empty slot. DISPUTED facts are not part of the timeline.
        timeline = temporal.undisputed(slot)
        if not timeline:
            others = self.store.other_context_facts(*n.slot)
            if others:
                ctxs = ", ".join(sorted({f.context for f in others}))
                return self._add_active(n, "COEXIST", "R2-other-context",
                                        f"New context '{n.context}'; also known for: {ctxs}. Both hold.")
            return self._add_active(n, "ADD", "R2-empty-slot", "Nothing known for this slot yet.")

        # R3 multi-valued attribute: values accumulate.
        if cardinality(n.attribute, self.attributes) == "multi":
            return self._add_active(n, "COEXIST", "R3-multi-valued",
                                    f"'{n.attribute}' holds several values at once.")

        # R4 relation, against the fact covering N's date (or the first one after it).
        pred = temporal.covering(timeline, n.valid_from)
        succ = temporal.successor(timeline, n.valid_from)
        ref = pred or succ
        action, rule, merged, why = self._relation(ref, n)

        # R5 out-of-order: something newer already exists. Insert into the gap as HISTORICAL.
        if succ is not None:
            return self._insert_in_gap(n, pred, succ, why)

        if pred is None or pred.status != ACTIVE or pred.valid_to is not None:
            raise RuntimeError(f"slot {n.slot} timeline is inconsistent at {n.valid_from}")
        active = pred

        # R6 trust gap: a single weak source does not close a trusted fact, nor sit beside it
        # in active memory because the LLM judged COEXIST.
        if n.trust < active.confidence - config.TRUST_GAP - EPS:
            return self._dispute(n, active)

        if action == "COEXIST":     # only the LLM can say this for a single-valued slot
            return self._add_active(n, "COEXIST", rule, why)

        # R7 apply.
        return self._close_and_insert(n, active, action, rule, merged or n.value, why)

    def _find_duplicate(self, slot: list[Fact], n: _New) -> Fact | None:
        same = [f for f in slot if f.value_norm == n.value_norm
                and (temporal.covers(f, n.valid_from) or f.status == ACTIVE)]
        if not same:
            return None
        # Prefer the interval containing N's date, then undisputed, then the latest.
        same.sort(key=lambda f: f.valid_from, reverse=True)
        same.sort(key=lambda f: (not temporal.covers(f, n.valid_from), f.status == DISPUTED))
        return same[0]

    def _relation(self, old: Fact, n: _New) -> tuple[str, str, str | None, str]:
        """R4: (action, rule label, merged value or None, reason)."""
        if is_refinement(n.value_norm, old.value_norm):
            return ("MODIFY", "R4-superset", n.value,
                    f"'{n.value}' refines #{old.id} '{old.value}' (adds detail).")
        default = ("REPLACE", "R7-replace", None,
                   f"'{n.value}' differs from #{old.id} '{old.value}' for a single-valued attribute.")
        if not self.llm_available:
            return default
        data = self._ask(RELATION_PROMPT.format(old_value=old.value, new_value=n.value,
                                                attribute=n.attribute))
        if data is None:
            return default
        action = data.get("action")
        reason = str(data.get("reason") or "").strip()
        if action not in RELATIONS:
            return ("REPLACE", "R4-llm", None,
                    f"LLM answered {action!r}, not a valid relation; defaulting to REPLACE.")
        merged = data.get("merged_value") if action == "MODIFY" else None
        merged = merged.strip() if isinstance(merged, str) and merged.strip() else None
        return (action, "R4-llm", merged or (n.value if action == "MODIFY" else None),
                f"LLM judged {action} vs #{old.id} '{old.value}'" + (f": {reason}" if reason else "."))

    def _ask(self, prompt: str) -> dict | None:
        try:
            data = self.llm.call_json(prompt)
        except LLMUnavailable:
            return None                     # e.g. replay cache miss: plain rule fallback
        except LLMError:
            self._used_llm = self._llm_failed = True
            return None
        self._used_llm = True
        return data if isinstance(data, dict) else None

    # -- apply ------------------------------------------------------------------------
    def _insert(self, n: _New, status: str, valid_to: str | None = None,
                value: str | None = None) -> int:
        value = value or n.value
        vn = n.value_norm if value == n.value else norm_value(value, n.attribute, self.attributes)
        fid = self.store.add_fact(subject=n.subject, attribute=n.attribute, context=n.context,
                                  value=value, value_norm=vn, raw_text=n.raw_text,
                                  valid_from=n.valid_from, valid_to=valid_to, status=status,
                                  confidence=n.trust, observed_at=n.observed_at)
        self.store.attach_source(fid, n.source_id, n.observed_at, n.raw_text)
        self._refresh_confidence(fid)
        if n.depends_on:
            self.hooks.capture_dependencies(self.store, fid, n.depends_on, n.observed_at)
        return fid

    def _refresh_confidence(self, fact_id: int) -> float:
        c = self.hooks.confidence(self.store, fact_id)
        self.store.update_fact(fact_id, confidence=c)
        return c

    def _record(self, n: _New, *, action: str, rule: str, outcome: str, reason: str,
                new_fact_id: int | None, existing: int | None, refs: dict,
                stale: list[int] = ()) -> Outcome:
        if self._llm_failed:
            outcome += " (llm-fallback)"
        did = self.store.add_decision(action=action, outcome=outcome, rule=rule,
                                      created_at=n.observed_at, new_fact_id=new_fact_id,
                                      existing_fact_id=existing, reason=reason,
                                      used_llm=self._used_llm)
        status = self.store.get_fact(new_fact_id).status if new_fact_id else None
        return Outcome(decision_id=did, action=action, rule=rule, outcome=outcome, reason=reason,
                       used_llm=self._used_llm, new_fact_id=new_fact_id, new_status=status,
                       existing_fact_id=existing, refs=dict(refs), stale=tuple(stale))

    def _add_active(self, n: _New, action: str, rule: str, reason: str) -> Outcome:
        fid = self._insert(n, ACTIVE)
        return self._record(n, action=action, rule=rule, outcome="inserted ACTIVE",
                            reason=reason, new_fact_id=fid, existing=None, refs={})

    def _insert_in_gap(self, n: _New, pred: Fact | None, succ: Fact, why: str) -> Outcome:
        """R5: N.valid_to = successor.valid_from; the predecessor is truncated to N.valid_from.
        The ACTIVE fact never changes."""
        refs = {"precedes": succ.id}
        fid = self._insert(n, HISTORICAL, valid_to=succ.valid_from)
        self.store.add_link(fid, succ.id, "PRECEDES")
        outcome = f"inserted HISTORICAL [{n.valid_from}, {succ.valid_from})"
        if pred is not None:
            self.store.update_fact(pred.id, valid_to=n.valid_from)
            refs["truncates"] = pred.id
            outcome += f"; truncated #{pred.id} to end {n.valid_from}"
        reason = (f"Dated {n.valid_from}, before #{succ.id} '{succ.value}' (from {succ.valid_from}); "
                  f"inserted into the timeline gap, current value unchanged.")
        return self._record(n, action="COEXIST", rule="R5-out-of-order", outcome=outcome,
                            reason=reason, new_fact_id=fid,
                            existing=pred.id if pred else succ.id, refs=refs)

    def _dispute(self, n: _New, active: Fact) -> Outcome:
        fid = self._insert(n, DISPUTED)
        self.store.add_link(fid, active.id, "CONTRADICTS")
        reason = (f"Source {n.source_name} (trust {_fmt(n.trust)}) is too weak to override "
                  f"#{active.id} '{active.value}' (confidence {_fmt(active.confidence)}, "
                  f"gap > {config.TRUST_GAP}). Kept as DISPUTED; current value unchanged.")
        return self._record(n, action="REJECT", rule="R6-trust-gap", outcome="stored DISPUTED",
                            reason=reason, new_fact_id=fid, existing=active.id,
                            refs={"contradicts": active.id})

    def _close_and_insert(self, n: _New, old: Fact, action: str, rule: str, value: str,
                          why: str) -> Outcome:
        """R7: close `old` at N.valid_from, insert N as ACTIVE. REPLACE propagates staleness."""
        self.store.update_fact(old.id, valid_to=n.valid_from, status=HISTORICAL)
        fid = self._insert(n, ACTIVE, value=value)
        link, role = ("SUPERSEDES", "supersedes") if action == "REPLACE" else ("REFINES", "refines")
        self.store.add_link(fid, old.id, link)
        stale = []
        if action == "REPLACE":
            stale = self.hooks.propagate(self.store, self.store.get_fact(old.id),
                                         self.store.get_fact(fid), n.observed_at)
        outcome = f"inserted ACTIVE; #{old.id} closed at {n.valid_from} (HISTORICAL)"
        return self._record(n, action=action, rule=rule, outcome=outcome, reason=why,
                            new_fact_id=fid, existing=old.id, refs={role: old.id}, stale=stale)

    def _corroborate(self, fact: Fact, n: _New) -> Outcome:
        """R1: attach the source to the existing fact. A DISPUTED fact is re-checked against R6
        and promoted once it passes (§6.3 R1)."""
        before = fact.confidence
        added = self.store.attach_source(fact.id, n.source_id, n.observed_at, n.raw_text)
        after = self._refresh_confidence(fact.id)
        refs, stale = {"corroborates": fact.id}, []
        if added:
            outcome = f"corroborated #{fact.id} (confidence {_fmt(before)} -> {_fmt(after)})"
            if temporal.covers(fact, n.valid_from):
                reason = f"#{fact.id} already says '{fact.value}' for {n.valid_from}; {n.source_name} confirms it."
            else:   # the ACTIVE fact, dated after N: the value is confirmed, the start is not moved
                reason = (f"#{fact.id} already says '{fact.value}' (since {fact.valid_from}); "
                          f"{n.source_name} confirms the value. Its earlier date {n.valid_from} "
                          f"does not move the start.")
        else:
            outcome = f"corroborated #{fact.id} (same source; confidence unchanged)"
            reason = (f"#{fact.id} already says '{fact.value}'; {n.source_name} is already a source, "
                      f"so repeating it is not corroboration.")
        if fact.status == DISPUTED and added:
            promoted = self._maybe_promote(self.store.get_fact(fact.id), n.observed_at)
            if promoted is not None:
                refs["promoted"], stale, note = promoted
                outcome += f"; {note}"
        return self._record(n, action="REJECT", rule="R1-duplicate", outcome=outcome,
                            reason=reason, new_fact_id=None, existing=fact.id, refs=refs,
                            stale=stale)

    def _maybe_promote(self, disputed: Fact, now: str):
        """Place a DISPUTED fact on the timeline once R6 would no longer dispute it, i.e. its
        corroborated confidence is no longer below the rival's confidence minus TRUST_GAP. This
        is the same line R6 draws, so corroboration never weakens a claim: a source that would
        replace the active fact on its own still does after a weak source said the same first.
        Returns (fact id, stale ids, note) or None."""
        timeline = temporal.undisputed(self.store.slot_facts(*disputed.slot))
        pred = temporal.covering(timeline, disputed.valid_from)
        succ = temporal.successor(timeline, disputed.valid_from)
        rival = pred or succ
        if rival is None or disputed.confidence < rival.confidence - config.TRUST_GAP - EPS:
            return None
        if succ is not None:     # older than the current timeline: goes into the gap
            self.store.update_fact(disputed.id, status=HISTORICAL, valid_to=succ.valid_from)
            if pred is not None:
                self.store.update_fact(pred.id, valid_to=disputed.valid_from)
            self.store.add_link(disputed.id, succ.id, "PRECEDES")
            return disputed.id, [], f"promoted #{disputed.id} to HISTORICAL"
        self.store.update_fact(pred.id, valid_to=disputed.valid_from, status=HISTORICAL)
        self.store.update_fact(disputed.id, status=ACTIVE)
        self.store.add_link(disputed.id, pred.id, "SUPERSEDES")
        stale = self.hooks.propagate(self.store, self.store.get_fact(pred.id),
                                     self.store.get_fact(disputed.id), now)
        return disputed.id, stale, f"promoted #{disputed.id} to ACTIVE, superseding #{pred.id}"
