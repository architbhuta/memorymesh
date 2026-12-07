"""Deterministic normalization (PLAN.md §6.1, §6.2).

tests/test_dataset.py holds a reference implementation of key/norm_attribute/norm_value;
tests/test_normalize.py asserts this module agrees with it on every demo record.
"""
from __future__ import annotations

import difflib
import re
from typing import Iterable

from . import config


def key(s: str) -> str:
    """lowercase, trim, whitespace and hyphens become underscores."""
    return re.sub(r"[\s\-]+", "_", s.strip().lower())


def _alias_map(attributes: dict) -> dict[str, str]:
    return {key(a): name for name, spec in attributes.items() for a in spec["aliases"]}


def norm_attribute(attribute: str, attributes: dict | None = None) -> str:
    """Canonical attribute name: registry name, alias target, or the keyed input if unknown."""
    attributes = config.ATTRIBUTES if attributes is None else attributes
    k = key(attribute)
    if k in attributes:
        return k
    return _alias_map(attributes).get(k, k)


def norm_subject(subject: str, aliases: dict[str, str] | None = None) -> str:
    """Slug: lowercase, whitespace and underscores become hyphens. Optional alias map."""
    s = re.sub(r"[\s_]+", "-", subject.strip().lower())
    return (aliases or {}).get(s, s)


def norm_context(context: str | None) -> str:
    """Missing or blank context is the global slot."""
    if context is None or not context.strip():
        return config.GLOBAL_CONTEXT
    return re.sub(r"[\s_]+", "-", context.strip().lower())


def value_type(attribute: str, attributes: dict | None = None) -> str:
    attributes = config.ATTRIBUTES if attributes is None else attributes
    return attributes.get(attribute, {}).get("value_type", config.DEFAULT_VALUE_TYPE)


def cardinality(attribute: str, attributes: dict | None = None) -> str:
    attributes = config.ATTRIBUTES if attributes is None else attributes
    return attributes.get(attribute, {}).get("cardinality", config.DEFAULT_CARDINALITY)


def norm_value(value: str, attribute: str, attributes: dict | None = None) -> str:
    """Lowercase and collapse whitespace. Version-typed attributes reduce to the version number
    ("Python 3.12.0" -> "3.12"); text values such as "Postgres 15.4 with pgvector" are kept whole."""
    v = " ".join(value.strip().lower().split())
    if value_type(attribute, attributes) == "version":
        m = re.search(r"\d+(?:\.\d+)*", v)
        if m:   # no digits at all: keep the text rather than lose the value
            v = m.group(0)
            while v.endswith(".0") and v.count(".") > 1:
                v = v[:-2]
    return v


def tokens(value_norm: str) -> frozenset[str]:
    return frozenset(re.findall(r"[a-z0-9][a-z0-9.]*", value_norm.lower()))


def is_refinement(new_norm: str, old_norm: str) -> bool:
    """R4: the new value strictly extends the old one ("postgres" -> "postgres 15.4 with pgvector")."""
    new, old = tokens(new_norm), tokens(old_norm)
    return bool(old) and old < new


def match_attribute(attribute: str, known: Iterable[str]) -> tuple[str, str | None]:
    """Fuzzy-match an unknown attribute against attributes already stored for a subject (§6.2).

    Returns ("same", name) at ratio >= ATTR_SAME_RATIO, ("gray", name) in the gray band
    (ask the LLM if available, else treat as new), or ("new", None).
    """
    known = list(known)
    if attribute in known:
        return "same", attribute
    best, best_ratio = None, 0.0
    for name in known:
        r = difflib.SequenceMatcher(None, attribute, name).ratio()
        if r > best_ratio:
            best, best_ratio = name, r
    if best is not None and best_ratio >= config.ATTR_SAME_RATIO:
        return "same", best
    if best is not None and best_ratio >= config.ATTR_GRAY_RATIO:
        return "gray", best
    return "new", None
