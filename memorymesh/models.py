"""Row dataclasses (PLAN.md §5). Immutable: all changes go through Store."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Source:
    id: int
    name: str
    kind: str
    trust: float


@dataclass(frozen=True)
class Fact:
    id: int
    subject: str
    attribute: str
    context: str
    value: str
    value_norm: str
    raw_text: str
    valid_from: str
    valid_to: str | None
    status: str
    confidence: float
    stale_reason: str | None
    observed_at: str

    @property
    def slot(self) -> tuple[str, str, str]:
        return (self.subject, self.attribute, self.context)

    @property
    def is_stale(self) -> bool:
        return self.stale_reason is not None


@dataclass(frozen=True)
class FactSource:
    fact_id: int
    source_id: int
    source_name: str
    trust: float
    observed_at: str
    raw_text: str


@dataclass(frozen=True)
class Link:
    id: int
    from_fact: int
    to_fact: int
    type: str


@dataclass(frozen=True)
class Dependency:
    id: int
    fact_id: int
    dep_subject: str
    dep_attribute: str
    dep_context: str
    assumed_value: str


@dataclass(frozen=True)
class Decision:
    id: int
    new_fact_id: int | None
    existing_fact_id: int | None
    action: str
    outcome: str
    rule: str
    reason: str
    used_llm: bool
    created_at: str
