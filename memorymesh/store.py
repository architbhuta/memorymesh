"""SQLite storage: schema and CRUD only. No decision logic lives here (PLAN.md §5).

Mutating methods commit immediately unless called inside `with store.transaction():`,
which makes a multi-step change (e.g. close old fact + insert new + link) atomic.
"""
from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from typing import Iterable

from . import config
from .models import Decision, Dependency, Fact, FactSource, Link, Source

_STATUS = ",".join(f"'{s}'" for s in config.STATUSES)
_ACTION = ",".join(f"'{s}'" for s in config.ACTIONS)
_LINK = ",".join(f"'{s}'" for s in config.LINK_TYPES)

SCHEMA = f"""
CREATE TABLE IF NOT EXISTS sources (
    id    INTEGER PRIMARY KEY,
    name  TEXT NOT NULL UNIQUE,
    kind  TEXT NOT NULL,
    trust REAL NOT NULL CHECK (trust BETWEEN 0 AND 1)
);
CREATE TABLE IF NOT EXISTS facts (
    id          INTEGER PRIMARY KEY,
    subject     TEXT NOT NULL,
    attribute   TEXT NOT NULL,
    context     TEXT NOT NULL DEFAULT '{config.GLOBAL_CONTEXT}',
    value       TEXT NOT NULL,
    value_norm  TEXT NOT NULL,
    raw_text    TEXT NOT NULL DEFAULT '',
    valid_from  TEXT NOT NULL,
    valid_to    TEXT CHECK (valid_to IS NULL OR valid_to >= valid_from),
    status      TEXT NOT NULL CHECK (status IN ({_STATUS})),
    confidence  REAL NOT NULL CHECK (confidence BETWEEN 0 AND 1),
    stale_reason TEXT,
    observed_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_facts_slot ON facts (subject, attribute, context, status);
CREATE TABLE IF NOT EXISTS fact_sources (
    fact_id     INTEGER NOT NULL REFERENCES facts(id),
    source_id   INTEGER NOT NULL REFERENCES sources(id),
    observed_at TEXT NOT NULL,
    raw_text    TEXT NOT NULL DEFAULT '',
    PRIMARY KEY (fact_id, source_id)
);
CREATE TABLE IF NOT EXISTS links (
    id        INTEGER PRIMARY KEY,
    from_fact INTEGER NOT NULL REFERENCES facts(id),
    to_fact   INTEGER NOT NULL REFERENCES facts(id),
    type      TEXT NOT NULL CHECK (type IN ({_LINK})),
    UNIQUE (from_fact, to_fact, type)
);
CREATE TABLE IF NOT EXISTS dependencies (
    id            INTEGER PRIMARY KEY,
    fact_id       INTEGER NOT NULL REFERENCES facts(id),
    dep_subject   TEXT NOT NULL,
    dep_attribute TEXT NOT NULL,
    dep_context   TEXT NOT NULL DEFAULT '{config.GLOBAL_CONTEXT}',
    assumed_value TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_deps_key ON dependencies (dep_subject, dep_attribute, dep_context);
CREATE TABLE IF NOT EXISTS decisions (
    id               INTEGER PRIMARY KEY,
    new_fact_id      INTEGER REFERENCES facts(id),
    existing_fact_id INTEGER REFERENCES facts(id),
    action           TEXT NOT NULL CHECK (action IN ({_ACTION})),
    outcome          TEXT NOT NULL,
    rule             TEXT NOT NULL,
    reason           TEXT NOT NULL DEFAULT '',
    used_llm         INTEGER NOT NULL DEFAULT 0 CHECK (used_llm IN (0, 1)),
    created_at       TEXT NOT NULL
);
"""

_TABLES = ("decisions", "dependencies", "links", "fact_sources", "facts", "sources")
_FACT_COLUMNS = {
    "subject", "attribute", "context", "value", "value_norm", "raw_text", "valid_from",
    "valid_to", "status", "confidence", "stale_reason", "observed_at",
}

_FACT_BY_VALID_FROM = "ORDER BY valid_from, id"


def _fact(row: sqlite3.Row) -> Fact:
    return Fact(**dict(row))


class Store:
    def __init__(self, path: str = ":memory:"):
        # check_same_thread=False: Streamlit reruns script code on different threads.
        self.path = path
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA foreign_keys = ON")
        self._depth = 0
        self.db.executescript(SCHEMA)

    # -- transactions ------------------------------------------------------
    @contextmanager
    def transaction(self):
        self._depth += 1
        try:
            yield self
        except BaseException:
            self._depth -= 1
            if self._depth == 0:
                self.db.rollback()
            raise
        else:
            self._depth -= 1
            if self._depth == 0:
                self.db.commit()

    def _commit(self) -> None:
        if self._depth == 0:
            self.db.commit()

    def reset(self) -> None:
        """Drop all data (the UI's Reset DB button)."""
        for t in _TABLES:
            self.db.execute(f"DELETE FROM {t}")
        self.db.commit()

    def close(self) -> None:
        self.db.close()

    # -- sources -----------------------------------------------------------
    def add_source(self, name: str, kind: str, trust: float | None = None) -> int:
        """Get-or-create by name. An existing source keeps its stored kind and trust."""
        row = self.db.execute("SELECT id FROM sources WHERE name = ?", (name,)).fetchone()
        if row:
            return row["id"]
        if trust is None:
            trust = config.TRUST_DEFAULTS[kind]
        cur = self.db.execute("INSERT INTO sources (name, kind, trust) VALUES (?, ?, ?)",
                              (name, kind, trust))
        self._commit()
        return cur.lastrowid

    def get_source(self, ref: int | str) -> Source | None:
        col = "id" if isinstance(ref, int) else "name"
        row = self.db.execute(f"SELECT * FROM sources WHERE {col} = ?", (ref,)).fetchone()
        return Source(**dict(row)) if row else None

    def list_sources(self) -> list[Source]:
        return [Source(**dict(r)) for r in self.db.execute("SELECT * FROM sources ORDER BY id")]

    # -- facts -------------------------------------------------------------
    def add_fact(self, *, subject: str, attribute: str, context: str = config.GLOBAL_CONTEXT,
                 value: str, value_norm: str, raw_text: str = "", valid_from: str,
                 valid_to: str | None = None, status: str = "ACTIVE", confidence: float,
                 observed_at: str, stale_reason: str | None = None) -> int:
        cur = self.db.execute(
            """INSERT INTO facts (subject, attribute, context, value, value_norm, raw_text,
                   valid_from, valid_to, status, confidence, stale_reason, observed_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (subject, attribute, context, value, value_norm, raw_text, valid_from, valid_to,
             status, confidence, stale_reason, observed_at))
        self._commit()
        return cur.lastrowid

    def get_fact(self, fact_id: int) -> Fact | None:
        row = self.db.execute("SELECT * FROM facts WHERE id = ?", (fact_id,)).fetchone()
        return _fact(row) if row else None

    def update_fact(self, fact_id: int, **fields) -> None:
        if not fields:
            return
        unknown = set(fields) - _FACT_COLUMNS
        if unknown:
            raise ValueError(f"cannot update fact columns: {sorted(unknown)}")
        sets = ", ".join(f"{c} = ?" for c in fields)
        cur = self.db.execute(f"UPDATE facts SET {sets} WHERE id = ?", (*fields.values(), fact_id))
        if cur.rowcount == 0:
            raise KeyError(f"no fact {fact_id}")
        self._commit()

    def all_facts(self) -> list[Fact]:
        return [_fact(r) for r in self.db.execute("SELECT * FROM facts ORDER BY id")]

    def slot_facts(self, subject: str, attribute: str, context: str,
                   statuses: Iterable[str] | None = None) -> list[Fact]:
        """Facts in one slot ordered by valid_from. Optionally filtered by status."""
        sql = "SELECT * FROM facts WHERE subject = ? AND attribute = ? AND context = ?"
        args: list = [subject, attribute, context]
        if statuses is not None:
            statuses = list(statuses)
            sql += f" AND status IN ({','.join('?' * len(statuses))})"
            args += statuses
        return [_fact(r) for r in self.db.execute(f"{sql} {_FACT_BY_VALID_FROM}", args)]

    def other_context_facts(self, subject: str, attribute: str, context: str) -> list[Fact]:
        """ACTIVE facts for the same subject and attribute in other contexts."""
        rows = self.db.execute(
            f"""SELECT * FROM facts WHERE subject = ? AND attribute = ? AND context != ?
                AND status = 'ACTIVE' {_FACT_BY_VALID_FROM}""", (subject, attribute, context))
        return [_fact(r) for r in rows]

    def facts_with_status(self, status: str) -> list[Fact]:
        return [_fact(r) for r in self.db.execute(
            "SELECT * FROM facts WHERE status = ? ORDER BY id", (status,))]

    def stale_facts(self) -> list[Fact]:
        return [_fact(r) for r in self.db.execute(
            "SELECT * FROM facts WHERE stale_reason IS NOT NULL ORDER BY id")]

    def subjects(self) -> list[str]:
        return [r[0] for r in self.db.execute("SELECT DISTINCT subject FROM facts ORDER BY subject")]

    def attributes_for_subject(self, subject: str) -> list[str]:
        return [r[0] for r in self.db.execute(
            "SELECT DISTINCT attribute FROM facts WHERE subject = ? ORDER BY attribute", (subject,))]

    def slots(self) -> list[tuple[str, str, str]]:
        return [(r[0], r[1], r[2]) for r in self.db.execute(
            "SELECT DISTINCT subject, attribute, context FROM facts ORDER BY subject, attribute, context")]

    # -- provenance --------------------------------------------------------
    def attach_source(self, fact_id: int, source_id: int, observed_at: str, raw_text: str = "") -> bool:
        """Attach a source to a fact. Returns False if this source is already attached
        (a source repeating itself is not corroboration)."""
        if self.db.execute("SELECT 1 FROM fact_sources WHERE fact_id = ? AND source_id = ?",
                           (fact_id, source_id)).fetchone():
            return False
        self.db.execute(
            "INSERT INTO fact_sources (fact_id, source_id, observed_at, raw_text) VALUES (?, ?, ?, ?)",
            (fact_id, source_id, observed_at, raw_text))
        self._commit()
        return True

    def fact_sources(self, fact_id: int) -> list[FactSource]:
        rows = self.db.execute(
            """SELECT fs.fact_id, fs.source_id, s.name AS source_name, s.trust,
                      fs.observed_at, fs.raw_text
               FROM fact_sources fs JOIN sources s ON s.id = fs.source_id
               WHERE fs.fact_id = ? ORDER BY fs.observed_at, fs.source_id""", (fact_id,))
        return [FactSource(**dict(r)) for r in rows]

    # -- links -------------------------------------------------------------
    def add_link(self, from_fact: int, to_fact: int, type: str) -> int:
        """Idempotent: re-adding an existing link returns its id."""
        # Not INSERT OR IGNORE: that would also swallow CHECK violations (bad link type).
        row = self.db.execute("SELECT id FROM links WHERE from_fact=? AND to_fact=? AND type=?",
                              (from_fact, to_fact, type)).fetchone()
        if row:
            return row["id"]
        cur = self.db.execute("INSERT INTO links (from_fact, to_fact, type) VALUES (?, ?, ?)",
                              (from_fact, to_fact, type))
        self._commit()
        return cur.lastrowid

    def links(self, fact_id: int | None = None) -> list[Link]:
        if fact_id is None:
            rows = self.db.execute("SELECT * FROM links ORDER BY id")
        else:
            rows = self.db.execute(
                "SELECT * FROM links WHERE from_fact = ? OR to_fact = ? ORDER BY id", (fact_id, fact_id))
        return [Link(**dict(r)) for r in rows]

    # -- dependencies ------------------------------------------------------
    def add_dependency(self, fact_id: int, dep_subject: str, dep_attribute: str,
                       dep_context: str, assumed_value: str) -> int:
        cur = self.db.execute(
            """INSERT INTO dependencies (fact_id, dep_subject, dep_attribute, dep_context, assumed_value)
               VALUES (?, ?, ?, ?, ?)""",
            (fact_id, dep_subject, dep_attribute, dep_context, assumed_value))
        self._commit()
        return cur.lastrowid

    def dependencies_of(self, fact_id: int) -> list[Dependency]:
        return [Dependency(**dict(r)) for r in self.db.execute(
            "SELECT * FROM dependencies WHERE fact_id = ? ORDER BY id", (fact_id,))]

    def dependents_of(self, subject: str, attribute: str, context: str) -> list[Dependency]:
        """Dependencies that point at this slot (the dependents are `.fact_id`)."""
        return [Dependency(**dict(r)) for r in self.db.execute(
            """SELECT * FROM dependencies
               WHERE dep_subject = ? AND dep_attribute = ? AND dep_context = ? ORDER BY id""",
            (subject, attribute, context))]

    def set_assumed_value(self, dependency_id: int, assumed_value: str) -> None:
        self.db.execute("UPDATE dependencies SET assumed_value = ? WHERE id = ?",
                        (assumed_value, dependency_id))
        self._commit()

    def all_dependencies(self) -> list[Dependency]:
        return [Dependency(**dict(r)) for r in self.db.execute("SELECT * FROM dependencies ORDER BY id")]

    # -- decisions ---------------------------------------------------------
    def add_decision(self, *, action: str, outcome: str, rule: str, created_at: str,
                     new_fact_id: int | None = None, existing_fact_id: int | None = None,
                     reason: str = "", used_llm: bool = False) -> int:
        cur = self.db.execute(
            """INSERT INTO decisions (new_fact_id, existing_fact_id, action, outcome, rule,
                   reason, used_llm, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (new_fact_id, existing_fact_id, action, outcome, rule, reason, int(used_llm), created_at))
        self._commit()
        return cur.lastrowid

    def decisions(self) -> list[Decision]:
        out = []
        for r in self.db.execute("SELECT * FROM decisions ORDER BY id"):
            d = dict(r)
            d["used_llm"] = bool(d["used_llm"])
            out.append(Decision(**d))
        return out
