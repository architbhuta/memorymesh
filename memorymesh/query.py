"""Question -> structured query (PLAN.md §6.7, §11).

    p = parse("What Python version did prod-server-1 run in January 2026?", now="2026-05-15",
              known_subjects=store.subjects(), llm=llm)
    p.as_dict()  # {"intent": "AS_OF", "subject": "prod-server-1", "attribute": "python_version",
                 #  "context": None, "date": None, "range": ["2026-01-01", "2026-02-01"]}

Intents: CURRENT, AS_OF, HISTORY, STALE, DISPUTED, SOURCES. A single day sets `date`; a month or
year sets `range = [start, end)`; never both.

With an LLM available it supplies intent, subject, attribute and context. Dates are different:
the deterministic parser always wins when it finds one, because it uses the simulated clock
(`now`) and does the calendar arithmetic exactly; the model's date is used only when the text has
none. Any LLM failure or unusable answer degrades to the keyword rules (`fallback_reason` says
why). With no LLM the keyword rules are the whole parser. The wall clock is never read.

Keyword rules, in priority order: STALE, DISPUTED, SOURCES, HISTORY, then AS_OF if the text names
a date or range, else CURRENT. Subjects match the known ones (hyphen, space and underscore are
interchangeable), else a hyphenated identifier such as "billing-api". Attributes match the
registry names and aliases plus any extra known attributes; the longest phrase wins.

Open-ended periods ("before March 2026", "since 2026", "between January and March") are refused
with a problem, never answered as if they said "in"; only a day, a month or a year is supported.

`problems` lists what the parser could not tell, in words fit to show the user (§12). A slot
question with neither subject nor attribute is the only unanswerable case; subject alone or
attribute alone can still be answered across the memory.
"""
from __future__ import annotations

import datetime as _dt
import re
from dataclasses import dataclass

from . import config, temporal
from .extractor import find_subject
from .llm import LLM, LLMError, LLMUnavailable
from .normalize import norm_attribute, norm_context, norm_subject

INTENTS = ("CURRENT", "AS_OF", "HISTORY", "STALE", "DISPUTED", "SOURCES")
SLOT_INTENTS = ("CURRENT", "AS_OF", "HISTORY", "SOURCES")

QUERY_PROMPT = """Parse the question into JSON:
{{"intent":"CURRENT"|"AS_OF"|"HISTORY"|"STALE"|"DISPUTED"|"SOURCES",
 "subject":str|null,"attribute":str|null,"context":str|null,"date":"YYYY-MM-DD"|null}}
Known subjects: {known_subjects}. Known attributes: {known_attributes}. Today: {now}.
Question: {question}"""


@dataclass(frozen=True)
class ParsedQuery:
    intent: str
    subject: str | None = None
    attribute: str | None = None
    context: str | None = None
    date: str | None = None
    range: tuple[str, str] | None = None
    mode: str = "rules"                  # "llm" | "rules"
    fallback_reason: str | None = None   # why the LLM path was abandoned, if it was
    problems: tuple[str, ...] = ()

    def as_dict(self) -> dict:
        """The six slots, in the shape of data/demo_questions.json `expected_parse`."""
        return {"intent": self.intent, "subject": self.subject, "attribute": self.attribute,
                "context": self.context, "date": self.date,
                "range": list(self.range) if self.range else None}


# -- dates -------------------------------------------------------------------------

@dataclass(frozen=True)
class When:
    date: str | None = None
    range: tuple[str, str] | None = None
    invalid: str | None = None      # text that looked like a date but is not one
    open_ended: str | None = None   # "before March 2026": not a day, month or year; refused


_MONTH_NUM = {m: i for i, names in enumerate(
    [("january", "jan"), ("february", "feb"), ("march", "mar"), ("april", "apr"), ("may",),
     ("june", "jun"), ("july", "jul"), ("august", "aug"), ("september", "sept", "sep"),
     ("october", "oct"), ("november", "nov"), ("december", "dec")], start=1) for m in names}
_MONTH = r"(?P<m>" + "|".join(sorted(_MONTH_NUM, key=len, reverse=True)) + r")\.?"
_PREP = r"(?:in|during|of|since|on|from|until|through|by|before|after|for)"
_ORD = r"(?:st|nd|rd|th)?"

# "before March 2026", "since 2026", "between January and March": open-ended or two-sided
# periods. The parser answers for one day, month or year only, so these are refused rather than
# read as "in March 2026" (which gives a wrong answer).
_MONTH_ANY = r"(?:" + "|".join(sorted(_MONTH_NUM, key=len, reverse=True)) + r")\.?"
_OPEN_ENDED = re.compile(
    rf"\b(?:before|after|since|until|till|through|thru|by|from|prior\s+to|up\s+to|between)\s+"
    rf"(?:(?:early|late|mid|the\s+(?:start|end|beginning|middle)\s+of)\s+)?"
    rf"(?:\d{{4}}(?![\d.])|\d{{1,2}}{_ORD}\s+(?:of\s+)?{_MONTH_ANY}(?![\w-])|{_MONTH_ANY}(?![\w-]))", re.I)

# (kind, regex). The earliest match in the text wins; at the same position the longest.
_WHEN_PATTERNS = [
    ("iso", re.compile(r"(?<![\d-])(?P<iso>\d{4}-\d{2}-\d{2})(?![\d-])")),
    ("month_day", re.compile(rf"\b{_MONTH}\s+(?P<d>\d{{1,2}}){_ORD}(?:,?\s+(?P<y>\d{{4}}))?(?![\d:.-])", re.I)),
    ("day_month_year", re.compile(rf"\b(?P<d>\d{{1,2}}){_ORD}\s+(?:of\s+)?{_MONTH},?\s+(?P<y>\d{{4}})(?!\d)", re.I)),
    ("month_year", re.compile(rf"\b{_MONTH}\s+(?P<y>\d{{4}})(?!\d)", re.I)),
    ("prep_month", re.compile(rf"\b{_PREP}\s+{_MONTH}(?![\w-])", re.I)),
    ("year", re.compile(r"\b(?:in|during|of|for|throughout)\s+(?P<y>(?:19|20)\d{2})(?![\d.-])", re.I)),
    ("last_year", re.compile(r"\blast\s+year\b", re.I)),
    ("this_year", re.compile(r"\bthis\s+year\b", re.I)),
    ("last_month", re.compile(r"\blast\s+month\b", re.I)),
    ("this_month", re.compile(r"\bthis\s+month\b", re.I)),
    ("yesterday", re.compile(r"\byesterday\b", re.I)),
]


def _month_bounds(year: int, month: int) -> tuple[str, str]:
    return temporal.month_range(year, month)


def _resolve(kind: str, m: re.Match, today: _dt.date) -> When:
    g = m.groupdict()
    if kind == "iso":
        return When(date=temporal.check_date(g["iso"]))
    if kind == "yesterday":
        return When(date=(today - _dt.timedelta(days=1)).isoformat())
    if kind == "last_year":
        return When(range=temporal.year_range(today.year - 1))
    if kind == "this_year":
        return When(range=temporal.year_range(today.year))
    if kind == "this_month":
        return When(range=_month_bounds(today.year, today.month))
    if kind == "last_month":
        first = today.replace(day=1) - _dt.timedelta(days=1)
        return When(range=_month_bounds(first.year, first.month))
    if kind == "year":
        return When(range=temporal.year_range(int(g["y"])))
    month = _MONTH_NUM[g["m"].lower()]
    if kind == "month_year":
        return When(range=_month_bounds(int(g["y"]), month))
    if kind == "prep_month":
        year = today.year if (today.year, month) <= (today.year, today.month) else today.year - 1
        return When(range=_month_bounds(year, month))
    day = int(g["d"])                                   # month_day, day_month_year
    if g.get("y"):
        return When(date=_dt.date(int(g["y"]), month, day).isoformat())
    d = _dt.date(today.year, month, day)
    return When(date=(d if d <= today else d.replace(year=today.year - 1)).isoformat())


def parse_when(text: str, now: str) -> When:
    """The first date or range named in `text`, relative to the simulated clock `now`."""
    today = _dt.date.fromisoformat(temporal.check_date(now))
    if m := _OPEN_ENDED.search(text):
        return When(open_ended=m.group(0))
    hits = []
    for kind, rx in _WHEN_PATTERNS:
        for m in rx.finditer(text):
            # rank by where the date itself starts, so "on March 1, 2026" is the day, not "on March"
            # and measure length from there too: a leading "on"/"in" must not make "on March"
            # outrank "March 1"
            first = next((name for name in rx.groupindex if m.start(name) >= 0), None)
            start = m.start(first) if first else m.start()
            hits.append((start, -(m.end() - start), kind, m))
    invalid = None
    for _, _, kind, m in sorted(hits, key=lambda h: h[:2]):
        try:
            return _resolve(kind, m, today)
        except ValueError:
            invalid = invalid or m.group(0)
    return When(invalid=invalid)


# -- intent ------------------------------------------------------------------------

_INTENT_RULES = [
    ("STALE", re.compile(r"outdated|out[\s-]of[\s-]date|\bstale\b|\bneeds?\s+(?:a\s+)?(?:re-?)?(?:check|review|verif)|"
                         r"re-?verif|\bexpired?\b|no\s+longer\s+(?:valid|reliable|accurate)", re.I)),
    ("DISPUTED", re.compile(r"disput|conflict|contradict|disagree|unreliable|questionable|\bdoubt|unverified|"
                            r"\brejected\b", re.I)),
    ("SOURCES", re.compile(r"\bsources?\b|provenance|\bwhere\b.*\b(?:come|comes|came|from|learn|learned|get|got)\b|"
                           r"\bwho\b.*\b(?:said|says|reported|told|claims?|stated|wrote)\b|corroborat|evidence|"
                           r"according\s+to|how\s+(?:do|did)\s+we\s+know|\bcited\b", re.I)),
    ("HISTORY", re.compile(r"\bhistor(?:y|ical)\b|timeline|over\s+time|evolution|evolved|changed\s+over|"
                           r"\bhas\s+changed\b|\bhave\s+changed\b|\bused\s+to\b|\bpreviously\b|\bformerly\b|"
                           r"\b(?:earlier|past|previous)\s+(?:versions?|values?)\b|"
                           r"\ball\s+(?:the\s+)?(?:versions|values)\b|\b(?:every|each)\s+version\b", re.I)),
]


def _intent(question: str, has_when: bool) -> str:
    for name, rx in _INTENT_RULES:
        if rx.search(question):
            return name
    return "AS_OF" if has_when else "CURRENT"


# -- slots -------------------------------------------------------------------------

def _phrase(name: str) -> re.Pattern:
    words = re.split(r"[\s_-]+", name.strip())
    return re.compile(r"(?<![\w])" + r"[\s_-]+".join(re.escape(w) for w in words) + r"s?(?![\w])", re.I)


def find_attribute(question: str, known_attributes=None) -> str | None:
    """The attribute named in the question: registry names and aliases plus `known_attributes`;
    the longest matching phrase wins, then the earliest."""
    phrases: dict[str, str] = {}
    for name, spec in config.ATTRIBUTES.items():
        phrases[name] = name
        for alias in spec["aliases"]:
            phrases[alias] = name
    for name in known_attributes or ():
        phrases.setdefault(name, norm_attribute(name))
    best = None
    for phrase, name in phrases.items():
        m = _phrase(phrase).search(question)
        if m and (best is None or (len(phrase), -m.start()) > best[0]):
            best = ((len(phrase), -m.start()), name)
    return best[1] if best else None


def find_context(question: str, known_contexts=()) -> str | None:
    words = dict(config.CONTEXT_ALIASES)
    for c in known_contexts:
        if c and norm_context(c) != config.GLOBAL_CONTEXT:
            words[c.strip().lower()] = norm_context(c)
    best = None
    for word, ctx in words.items():
        pat = r"(?<![\w-])" + r"[\s_-]+".join(re.escape(w) for w in re.split(r"[\s_-]+", word)) + r"(?![\w-])"
        m = re.search(pat, question, re.I)
        if m and (best is None or (m.start(), -len(word)) < best[0]):
            best = ((m.start(), -len(word)), ctx)
    return best[1] if best else None


# -- problems ----------------------------------------------------------------------

def _problems(question: str, intent: str, subject, attribute, when: When, known_subjects, known_attributes):
    out = []
    if not question.strip():
        out.append("The question is empty.")
    elif intent in SLOT_INTENTS and subject is None and attribute is None:
        subs = ", ".join(known_subjects) or "(none yet)"
        attrs = ", ".join(known_attributes) or "(none)"
        out.append(f"I couldn't tell which subject or attribute you mean; known subjects are: {subs}; "
                   f"known attributes are: {attrs}.")
    if when.open_ended and intent in SLOT_INTENTS:
        out.append(f"I can answer for a day, a month or a year, not '{when.open_ended}'. "
                   f"Ask for example \"in March 2026\" or \"on 2026-03-01\".")
    if when.invalid and when.date is None and when.range is None:
        out.append(f"I couldn't read the date {when.invalid!r}.")
    return tuple(out)


# -- LLM ---------------------------------------------------------------------------

def _opt_str(name: str, v) -> str | None:
    if v is None:
        return None
    if not isinstance(v, str):
        raise LLMError(f"model answer: {name} must be a string or null, got {v!r}")
    return v.strip() or None


def _from_llm(data: dict, when: When) -> dict:
    intent = data.get("intent")
    if not isinstance(intent, str) or intent.strip().upper() not in INTENTS:
        raise LLMError(f"model answer has no valid intent: {intent!r}")
    intent = intent.strip().upper()
    subject, attribute = _opt_str("subject", data.get("subject")), _opt_str("attribute", data.get("attribute"))
    context = _opt_str("context", data.get("context"))
    date = _opt_str("date", data.get("date"))
    if date is not None:
        try:
            temporal.check_date(date)
        except ValueError as e:
            raise LLMError(f"model answer: bad date: {e}") from e
    if when.date or when.range:                 # deterministic dates win
        date, rng = when.date, when.range
    else:
        rng = None
    if intent == "CURRENT" and (date or rng):
        intent = "AS_OF"
    if intent == "AS_OF" and not (date or rng):
        raise LLMError("model answered AS_OF but no date is stated")
    return dict(intent=intent, date=date, range=rng,
                subject=norm_subject(subject) if subject else None,
                attribute=norm_attribute(attribute) if attribute else None,
                context=norm_context(context) if context else None)


# -- entry point -------------------------------------------------------------------

def parse(question: str, *, now: str, known_subjects=(), known_attributes=None,
          known_contexts=(), llm: LLM | None = None) -> ParsedQuery:
    """Parse a question. `now` is the simulated clock; `known_*` come from the store."""
    temporal.check_date(now)
    subjects = [s for s in known_subjects if s]
    attributes = list(config.ATTRIBUTES if known_attributes is None
                      else dict.fromkeys([*config.ATTRIBUTES, *known_attributes]))
    when = parse_when(question, now)

    def rules() -> dict:
        attribute = find_attribute(question, known_attributes)
        return dict(intent=_intent(question, bool(when.date or when.range)),
                    subject=(norm_subject(s) if (s := find_subject(question, subjects, attribute)) else None),
                    attribute=attribute, context=find_context(question, known_contexts),
                    date=when.date, range=when.range)

    mode, reason, slots = "rules", None, None
    if llm is not None and llm.available:
        try:
            prompt = QUERY_PROMPT.format(known_subjects=", ".join(subjects) or "(none)",
                                         known_attributes=", ".join(attributes), now=now, question=question)
            slots, mode = _from_llm(llm.call_json(prompt), when), "llm"
        except LLMError as e:       # includes LLMUnavailable
            reason = f"LLM unavailable: {e}" if isinstance(e, LLMUnavailable) else str(e)
    if slots is None:
        slots = rules()
    problems = _problems(question, slots["intent"], slots["subject"], slots["attribute"], when,
                         subjects, attributes)
    return ParsedQuery(mode=mode, fallback_reason=reason, problems=problems, **slots)
