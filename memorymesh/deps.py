"""Dependency capture and staleness propagation (PLAN.md §6.6).

A fact can declare what it depends on, by slot key `(subject, attribute, context)` and not by
fact id, so the link survives that slot's value being replaced. Each dependency remembers the
`assumed_value`: the slot's ACTIVE `value_norm` when the dependency was captured.

    capture_dependencies(store, fact_id, keys, now)   the engine, after inserting a fact
    propagate(store, old, new, now) -> [fact_id]      the engine, after a REPLACE or a promotion
    confirm_still_valid(store, fact_id, now)          the user: "yes, that is still right"

Staleness is a flag (`facts.stale_reason`), never a status change: the dependent stays ACTIVE
and keeps its interval; retrieval just warns about it.

Decisions worth knowing:
* A dependency on a slot with no ACTIVE fact is still recorded, with `assumed_value = UNKNOWN`
  (""). Nothing was assumed, so `propagate` never flags it; `confirm_still_valid` binds it to
  the then-current value.
* Only ACTIVE dependents are flagged. A HISTORICAL or DISPUTED dependent is not "currently
  relied on", so a warning on it would be noise.
* "changed from X" is X as the dependent assumed it, not the previous value of the slot, so a
  second change (3.10 -> 3.12 -> 3.13) reads "from 3.10 to 3.13".
* "on DATE" is the date the new value took effect (`new.valid_from`), not when it was learned.
* A change back to the assumed value clears that slot's segment of the warning (and the flag,
  if it was the only one).
* The caller decides when to propagate: the engine only calls it for REPLACE and for a promoted
  dispute, never for MODIFY, out-of-order inserts or DISPUTED facts.
"""
from __future__ import annotations

from . import temporal
from .models import Fact
from .store import Store

UNKNOWN = ""            # assumed_value of a dependency whose slot had no ACTIVE fact
_SEP = "; "


def _current_value(store: Store, key: tuple[str, str, str]) -> str:
    active = store.slot_facts(*key, statuses=["ACTIVE"])
    return active[-1].value_norm if active else UNKNOWN      # rows come ordered by valid_from


def capture_dependencies(store: Store, fact_id: int, keys: list[tuple[str, str, str]],
                         now: str) -> None:
    """Store one `dependencies` row per distinct key, assuming the slot's current ACTIVE value.

    `keys` are already normalized by the engine. A key equal to the fact's own slot is ignored
    (a fact cannot depend on itself), as are repeated keys."""
    temporal.check_date(now)
    own = store.get_fact(fact_id).slot
    seen = set()
    for key in keys:
        key = tuple(key)
        if key == own or key in seen:
            continue
        seen.add(key)
        store.add_dependency(fact_id, *key, _current_value(store, key))


def _segment(prefix: str, assumed: str, new: Fact) -> str:
    return f"{prefix}{assumed} to {new.value_norm} on {new.valid_from}"


def _with_segment(reason: str | None, prefix: str, segment: str) -> str:
    """Add `segment` to a stale reason, replacing the earlier segment about the same key."""
    parts = [p for p in (reason or "").split(_SEP) if p and not p.startswith(prefix)]
    return _SEP.join(parts + [segment])


def _without_segment(reason: str | None, prefix: str) -> str | None:
    parts = [p for p in (reason or "").split(_SEP) if p and not p.startswith(prefix)]
    return _SEP.join(parts) or None


def propagate(store: Store, old: Fact, new: Fact, now: str) -> list[int]:
    """`new` became the current value of its slot (`old` is the fact it replaced). Flag every
    ACTIVE dependent whose assumed value differs from `new.value_norm`. Returns their ids.

    A dependent whose assumed value is current again (3.10 -> 3.12 -> 3.10) loses the warning
    about this slot: what it relied on holds once more."""
    temporal.check_date(now)
    flagged: set[int] = set()
    for dep in store.dependents_of(*new.slot):
        if dep.assumed_value == UNKNOWN:
            continue
        dependent = store.get_fact(dep.fact_id)
        if dependent is None or dependent.status != "ACTIVE":
            continue
        prefix = f"Depends on {dep.dep_subject}.{dep.dep_attribute} ({dep.dep_context}), which changed from "
        if dep.assumed_value == new.value_norm:
            cleared = _without_segment(dependent.stale_reason, prefix)
            if cleared != dependent.stale_reason:
                store.update_fact(dep.fact_id, stale_reason=cleared)
            continue
        reason = _with_segment(dependent.stale_reason, prefix, _segment(prefix, dep.assumed_value, new))
        store.update_fact(dep.fact_id, stale_reason=reason)
        flagged.add(dep.fact_id)
    return sorted(flagged)


def confirm_still_valid(store: Store, fact_id: int, now: str) -> Fact:
    """The user checked: the fact still holds under the new values. Clear the flag and move
    every assumption to the current value of its slot. Returns the updated fact."""
    temporal.check_date(now)
    if store.get_fact(fact_id) is None:
        raise KeyError(f"no fact {fact_id}")
    with store.transaction():
        for dep in store.dependencies_of(fact_id):
            key = (dep.dep_subject, dep.dep_attribute, dep.dep_context)
            store.set_assumed_value(dep.id, _current_value(store, key))
        store.update_fact(fact_id, stale_reason=None)
    return store.get_fact(fact_id)
