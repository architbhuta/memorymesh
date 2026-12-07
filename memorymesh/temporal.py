"""Valid-time reasoning (PLAN.md §6.4).

Intervals are half-open: [valid_from, valid_to). valid_to = None means "until now".
Dates are ISO strings (YYYY-MM-DD), so string comparison is date comparison; every date
entering the system goes through `check_date` to keep that true.

No function here reads the wall clock.
"""
from __future__ import annotations

import datetime as _dt
from typing import Iterable

from .models import Fact

DISPUTED = "DISPUTED"


def check_date(d: str) -> str:
    """Return d if it is a valid YYYY-MM-DD date, else raise ValueError."""
    if not isinstance(d, str) or len(d) != 10:
        raise ValueError(f"expected a YYYY-MM-DD date, got {d!r}")
    _dt.date.fromisoformat(d)
    return d


def next_day(d: str) -> str:
    return (_dt.date.fromisoformat(d) + _dt.timedelta(days=1)).isoformat()


def day_range(d: str) -> tuple[str, str]:
    return check_date(d), next_day(d)


def month_range(year: int, month: int) -> tuple[str, str]:
    """[first day of month, first day of next month)."""
    start = _dt.date(year, month, 1)
    end = _dt.date(year + (month == 12), month % 12 + 1, 1)
    return start.isoformat(), end.isoformat()


def year_range(year: int) -> tuple[str, str]:
    return _dt.date(year, 1, 1).isoformat(), _dt.date(year + 1, 1, 1).isoformat()


# -- interval predicates ------------------------------------------------------

def covers(fact: Fact, date: str) -> bool:
    """date is inside [valid_from, valid_to). Empty intervals cover nothing."""
    return fact.valid_from <= date and (fact.valid_to is None or date < fact.valid_to)


def overlaps(fact: Fact, start: str, end: str) -> bool:
    """[valid_from, valid_to) intersects [start, end). Empty intervals overlap nothing."""
    if fact.valid_to is not None and fact.valid_to <= fact.valid_from:
        return False
    return fact.valid_from < end and (fact.valid_to is None or fact.valid_to > start)


# -- pure helpers over one slot's facts --------------------------------------

def _ordered(facts: Iterable[Fact]) -> list[Fact]:
    return sorted(facts, key=lambda f: (f.valid_from, f.id))


def undisputed(facts: Iterable[Fact]) -> list[Fact]:
    """The slot's timeline proper: DISPUTED facts are not part of it."""
    return _ordered(f for f in facts if f.status != DISPUTED)


def covering(facts: Iterable[Fact], date: str) -> Fact | None:
    """The undisputed fact whose interval contains date (the latest-starting one if several)."""
    hits = [f for f in undisputed(facts) if covers(f, date)]
    return hits[-1] if hits else None


def successor(facts: Iterable[Fact], date: str) -> Fact | None:
    """The earliest undisputed fact that starts strictly after date."""
    later = [f for f in undisputed(facts) if f.valid_from > date]
    return later[0] if later else None


# -- store queries ------------------------------------------------------------

def timeline(store, subject: str, attribute: str, context: str,
             include_disputed: bool = True) -> list[Fact]:
    """Every fact in the slot ordered by valid_from. The HISTORY answer passes
    include_disputed=False; the UI timeline shows DISPUTED facts marked."""
    facts = store.slot_facts(subject, attribute, context)
    return _ordered(facts) if include_disputed else undisputed(facts)


def as_of(store, subject: str, attribute: str, context: str, date: str) -> list[Fact]:
    """Facts true on `date`: not DISPUTED and valid_from <= date < valid_to."""
    check_date(date)
    return [f for f in undisputed(store.slot_facts(subject, attribute, context)) if covers(f, date)]


def during(store, subject: str, attribute: str, context: str, start: str, end: str) -> list[Fact]:
    """Facts true at any point of [start, end), e.g. a month: January 2026 gives 3.10 and 3.11."""
    check_date(start), check_date(end)
    return [f for f in undisputed(store.slot_facts(subject, attribute, context))
            if overlaps(f, start, end)]
