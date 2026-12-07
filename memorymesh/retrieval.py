"""Context-aware retrieval and templated answers (PLAN.md §6.7).

    a = ask(store, "What Python version did prod-server-1 run in January 2026?", now="2026-05-15")
    a.answer        # "Python 3.10, Python 3.11"      short; this is what gets scored
    a.explanation   # sources, validity intervals, lineage, disputes, stale warnings
    a.ok            # False when the question could not be answered (unreadable, nothing known)
    a.fact_ids      # the facts the answer is built from, for the UI to highlight
    a.warnings      # facts in the answer that dependency propagation flagged as possibly outdated

`ask` parses the question (query.py, with the vocabulary the store knows) and calls `answer`,
which looks things up deterministically. No LLM is needed to phrase anything, and nothing here
writes to the store or reads the wall clock.

Lookups, by intent:
    CURRENT   the ACTIVE facts of the matching slots
    AS_OF     temporal.as_of for a day, temporal.during for a month or year
    HISTORY   the timeline without DISPUTED facts (filtered by the date or range, if any)
    STALE     ACTIVE facts carrying a stale_reason
    DISPUTED  facts with status DISPUTED, set against the value they contradict
    SOURCES   the sources of the CURRENT facts (or the facts true on the given date)

Matching slots: subject and attribute narrow the search when given. With no context asked for,
every context is answered and labelled ("production: ...; staging: ..."). With a context asked
for, that slot wins, and a global slot answers when the context has no slot of its own.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

from . import config, provenance, temporal
from .llm import LLM
from .models import Fact
from .query import ParsedQuery, parse
from .store import Store

_VERB = {"SUPERSEDES": "Supersedes", "REFINES": "Refines", "PRECEDES": "Precedes",
         "CONTRADICTS": "Contradicts"}


@dataclass(frozen=True)
class Answer:
    answer: str
    explanation: str
    query: ParsedQuery
    ok: bool = True
    fact_ids: tuple[int, ...] = ()
    warnings: tuple[str, ...] = ()


def _refuse(q: ParsedQuery, answer_: str, explanation: str = "") -> Answer:
    return Answer(answer_, explanation, q, ok=False)


# -- entry points ------------------------------------------------------------------

def ask(store: Store, question: str, *, now: str, llm: LLM | None = None,
        as_of: str | None = None) -> Answer:
    """Parse `question` against the store's vocabulary and answer it. `now` is the simulated clock.

    `as_of` is the UI's date picker. It beats any date in the question text and turns a CURRENT
    question into AS_OF; HISTORY is filtered by it; STALE and DISPUTED ignore it."""
    if as_of is not None:
        temporal.check_date(as_of)
    slots = store.slots()
    q = parse(question, now=now, known_subjects=store.subjects(),
              known_attributes=sorted({a for _, a, _ in slots}),
              known_contexts=sorted({c for _, _, c in slots}), llm=llm)
    if as_of is not None and not q.problems:
        q = replace(q, date=as_of, range=None,
                    intent="AS_OF" if q.intent in ("CURRENT", "AS_OF") else q.intent)
    return answer(store, q)


def answer(store: Store, q: ParsedQuery) -> Answer:
    if q.problems:
        return _refuse(q, q.problems[0], " ".join(q.problems[1:]))
    if q.intent == "STALE":
        return _stale(store, q)
    if q.intent == "DISPUTED":
        return _disputed(store, q)
    if q.intent == "AS_OF" and not (q.date or q.range):
        return _refuse(q, "I need a date or a month to answer that.")
    return _slot_answer(store, q)


# -- slot selection ----------------------------------------------------------------

def _what(q: ParsedQuery) -> str:
    return " ".join(p for p in (q.subject, q.attribute, q.context) if p) or "that"


def _select(store: Store, q: ParsedQuery):
    """Matching slots as [(slot, note)], or an Answer explaining why there are none."""
    slots = store.slots()
    subjects = store.subjects()
    if q.subject and q.subject not in subjects:
        return _refuse(q, f"I have no facts about '{q.subject}'. Known subjects: "
                          f"{', '.join(subjects) or '(none yet)'}.")
    pairs = sorted({(s, a) for s, a, _ in slots
                    if q.subject in (None, s) and q.attribute in (None, a)})
    if not pairs:
        if q.subject:
            have = sorted({a for s, a, _ in slots if s == q.subject})
            return _refuse(q, f"{q.subject} has no '{q.attribute}' facts. It has: {', '.join(have)}.")
        known = sorted({a for _, a, _ in slots})
        return _refuse(q, f"I have no '{q.attribute}' facts. Known attributes: {', '.join(known) or '(none yet)'}.")
    chosen = []
    for s, a in pairs:
        contexts = sorted(c for ss, aa, c in slots if (ss, aa) == (s, a))
        if q.context is None:
            chosen += [((s, a, c), None) for c in contexts]
        elif q.context in contexts:
            chosen.append(((s, a, q.context), None))
        elif config.GLOBAL_CONTEXT in contexts:
            chosen.append(((s, a, config.GLOBAL_CONTEXT),
                           f"There is no {q.context}-specific value for {s} {a}; the global value applies."))
    if not chosen:
        known = sorted({c for s, a, c in slots if (s, a) in pairs})
        return _refuse(q, f"I have no facts for {_what(q)} in context '{q.context}'. "
                          f"Known contexts: {', '.join(known)}.")
    return chosen


def _facts(store: Store, slot, q: ParsedQuery) -> list[Fact]:
    s, a, c = slot
    if q.intent == "HISTORY":
        facts = temporal.timeline(store, s, a, c, include_disputed=False)
        if q.range:
            return [f for f in facts if temporal.overlaps(f, *q.range)]
        if q.date:
            return [f for f in facts if temporal.covers(f, q.date)]
        return facts
    if q.range:
        return temporal.during(store, s, a, c, *q.range)
    if q.date:
        return temporal.as_of(store, s, a, c, q.date)
    return store.slot_facts(s, a, c, statuses=["ACTIVE"])


# -- text helpers ------------------------------------------------------------------

def _label(slots_with_facts):
    subjects = {s for s, _, _ in slots_with_facts}
    attrs = {a for _, a, _ in slots_with_facts}
    contexts = {c for _, _, c in slots_with_facts}

    def label(slot) -> str:
        s, a, c = slot
        return " ".join(p for p, many in ((s, len(subjects) > 1), (a, len(attrs) > 1),
                                          (c, len(contexts) > 1)) if many)
    return label


def _name(f: Fact) -> str:
    base = f"{f.subject} {f.attribute}"
    return base if f.context == config.GLOBAL_CONTEXT else f"{base} ({f.context})"


def _interval(f: Fact) -> str:
    return f"since {f.valid_from}" if f.valid_to is None else f"{f.valid_from} to {f.valid_to}"


def _validity(f: Fact) -> str:
    return f"Valid since {f.valid_from}." if f.valid_to is None else f"Valid {f.valid_from} to {f.valid_to}."


def lineage(store: Store, f: Fact) -> list[str]:
    """What this fact did to others, e.g. "Supersedes Python 3.10 (historical)." Links that point
    AT the fact are not its own lineage."""
    out = []
    for link in store.links(f.id):
        if link.from_fact != f.id:
            continue
        target = store.get_fact(link.to_fact)
        out.append(f"{_VERB[link.type]} {target.value} ({target.status.lower()}).")
    return out


def _fact_line(store: Store, f: Fact, prefix: str) -> str:
    parts = [_validity(f), f"Source: {provenance.describe_sources(store, f.id)}.", *lineage(store, f)]
    if f.stale_reason:
        parts.append(f"May be outdated: {f.stale_reason}.")
    return prefix + " ".join(parts)


def _warning(f: Fact) -> str:
    return f"{_name(f)} ({f.value}) may be outdated: {f.stale_reason}"


def _disputed_notes(store: Store, slot) -> list[str]:
    return [f"Disputed, not counted: {d.value} claimed by {provenance.describe_sources(store, d.id)}."
            for d in store.slot_facts(*slot, statuses=["DISPUTED"])]


def _source_lines(store: Store, f: Fact) -> list[str]:
    srcs = provenance.sources(store, f.id)
    lines = [f"{f.value}: {len(srcs)} source{'s' if len(srcs) > 1 else ''}"]
    for s in srcs:
        quote = f': "{s.raw_text}"' if s.raw_text else ""
        lines.append(f"- {s.source_name} (trust {s.trust:.4g}, {s.observed_at}){quote}")
    return lines


# -- CURRENT / AS_OF / HISTORY / SOURCES -------------------------------------------

def _slot_answer(store: Store, q: ParsedQuery) -> Answer:
    chosen = _select(store, q)
    if isinstance(chosen, Answer):
        return chosen
    found = [(slot, note, facts) for slot, note in chosen if (facts := _facts(store, slot, q))]
    if not found:
        return _no_value(store, q, chosen)
    label = _label([slot for slot, _, _ in found])
    flat = [f for _, _, facts in found for f in facts]
    single = len(flat) == 1
    groups, lines, notes = [], [], []
    for slot, note, facts in found:
        lab = label(slot)
        if note:
            notes.append(note)
        if q.intent == "HISTORY":
            items = [f"{f.value} ({_interval(f)})" for f in facts]
            groups.append(f"{lab}: " + "; ".join(items) if lab else "; ".join(items))
        elif q.intent == "SOURCES":
            items = [f"{f.value}: {provenance.describe_sources(store, f.id)}" for f in facts]
            groups.append(f"{lab}: " + "; ".join(items) if lab else "; ".join(items))
        else:
            values = ", ".join(f.value for f in facts)
            groups.append(f"{lab}: {values}" if lab else values)
        for f in facts:
            if q.intent == "SOURCES":
                lines += _source_lines(store, f)
            else:
                prefix = "" if single else f"{f.value}{f' ({lab})' if lab else ''}: "
                lines.append(_fact_line(store, f, prefix))
        if q.intent in ("CURRENT", "SOURCES") and not (q.date or q.range):
            lines += _disputed_notes(store, slot)
    warnings = tuple(_warning(f) for f in flat if f.stale_reason)
    explanation = "\n".join([*notes, *lines])
    return Answer("; ".join(groups), explanation, q, True, tuple(f.id for f in flat), warnings)


def _no_value(store: Store, q: ParsedQuery, chosen) -> Answer:
    what = _what(q)
    if q.date:
        msg = f"No known value for {what} on {q.date}."
    elif q.range:
        msg = f"No known value for {what} between {q.range[0]} and {q.range[1]}."
    elif q.intent == "HISTORY":
        msg = f"No history for {what}."
    else:
        msg = f"No current value for {what}."
    known = [f for slot, _ in chosen for f in temporal.undisputed(store.slot_facts(*slot))]
    explanation = f"The earliest known value starts {min(f.valid_from for f in known)}." if known else ""
    return _refuse(q, msg, explanation)


# -- STALE / DISPUTED --------------------------------------------------------------

def _in_scope(q: ParsedQuery, f: Fact) -> bool:
    return (q.subject in (None, f.subject) and q.attribute in (None, f.attribute)
            and q.context in (None, f.context))


def _stale(store: Store, q: ParsedQuery) -> Answer:
    facts = [f for f in store.stale_facts() if f.status == "ACTIVE" and _in_scope(q, f)]
    if not facts:
        return Answer("Nothing is flagged as possibly outdated.",
                      "No active fact depends on a value that has since changed.", q)
    return Answer("; ".join(f"{_name(f)}: {f.value}" for f in facts),
                  "\n".join(f"{_name(f)}: {f.value} may be outdated. {f.stale_reason}." for f in facts),
                  q, True, tuple(f.id for f in facts), tuple(_warning(f) for f in facts))


def _disputed(store: Store, q: ParsedQuery) -> Answer:
    facts = [f for f in store.facts_with_status("DISPUTED") if _in_scope(q, f)]
    if not facts:
        return Answer("Nothing is disputed.", "No claim is currently kept out of active memory.", q)
    items, lines = [], []
    for d in facts:
        names = ", ".join(s.source_name for s in provenance.sources(store, d.id))
        items.append(f"{_name(d)}: {d.value} (source: {names})")
        active = store.slot_facts(*d.slot, statuses=["ACTIVE"])
        against = " and ".join(f"{a.value} ({provenance.describe_sources(store, a.id)})" for a in active)
        line = f"{_name(d)}: {d.value} is claimed by {provenance.describe_sources(store, d.id)}"
        line += f", but the current value is {against}." if against else "."
        lines.append(f"{line} The claim is kept out of active memory.")
    return Answer("; ".join(items), "\n".join(lines), q, True, tuple(f.id for f in facts))
