"""Provenance and confidence (PLAN.md §6.5).

    confidence = 1 - prod(1 - trust_i)      over the DISTINCT sources attached to the fact

A second independent source always raises confidence and it can never pass 1. The same source
repeating itself is not corroboration: `fact_sources` has PRIMARY KEY (fact_id, source_id) and
`store.attach_source` refuses a repeat, so each source counts once.

Read helpers for retrieval and the UI:
    sources(store, fact_id)              FactSource rows (name, trust, observed_at, the source's
                                         own wording), the original source first
    corroboration_count(store, fact_id)  sources beyond the original one
    describe_sources(store, fact_id)     "migration-notice (0.9), corroborated by ops-runbook
                                         and monitoring-agent"

"Original" means earliest observed (ties: first attached). It is the source that introduced the
fact, which is how the answer should read: who said it, then who confirmed it.
"""
from __future__ import annotations

import math
from typing import Iterable

from .models import FactSource
from .store import Store


def noisy_or(trusts: Iterable[float]) -> float:
    """Probability that at least one independent source is right. No sources gives 0."""
    trusts = list(trusts)
    for t in trusts:
        if not 0.0 <= t <= 1.0:
            raise ValueError(f"trust must be between 0 and 1, got {t!r}")
    return 1 - math.prod(1 - t for t in trusts)


def sources(store: Store, fact_id: int) -> list[FactSource]:
    return store.fact_sources(fact_id)


def confidence(store: Store, fact_id: int) -> float:
    return noisy_or(fs.trust for fs in sources(store, fact_id))


def corroboration_count(store: Store, fact_id: int) -> int:
    return max(len(sources(store, fact_id)) - 1, 0)


def _join(names: list[str]) -> str:
    return names[0] if len(names) == 1 else f"{', '.join(names[:-1])} and {names[-1]}"


def describe_sources(store: Store, fact_id: int) -> str:
    srcs = sources(store, fact_id)
    if not srcs:
        return "no sources"
    first = f"{srcs[0].source_name} ({srcs[0].trust:.4g})"
    if len(srcs) == 1:
        return first
    return f"{first}, corroborated by {_join([s.source_name for s in srcs[1:]])}"
