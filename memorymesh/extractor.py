"""Text -> Claims (PLAN.md §6.1, §11).

Three ways in, from most to least structured:

    from_structured(subject, attribute, value, source, context=, date=, ...) -> Claim
        The form path. Validates and builds one Claim. No LLM, no guessing.

    extract(text, source, now=, llm=) -> Extraction
        Free text. With an LLM available it uses the §11 prompt; on LLMUnavailable, LLMError or
        an unusable answer it degrades to extract_rules. With no LLM it goes straight to rules.

    extract_rules(text, source, now=) -> Extraction
        Deterministic fallback for simple sentences ("prod-server-1 runs Python 3.12.").
        It reads the attributes in the registry (python version, OS, database, chat tools, wheel
        target). Anything it cannot read confidently lands in `skipped`; it never guesses.

The scripted demo is pre-structured and never calls this module.

Values are returned as stated ("Python 3.12"); the engine normalizes. Dates are YYYY-MM-DD and
"today"/"yesterday" are resolved against `now`, the simulated clock. The wall clock is never read.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from . import config, temporal
from .engine import Claim
from .llm import LLM, LLMError, LLMUnavailable

EXTRACTION_PROMPT = """You extract structured facts from text. Return ONLY JSON:
{{"facts":[{{"subject":str,"attribute":str,"value":str,"context":str|null,
"effective_date":"YYYY-MM-DD"|null,
"depends_on":[{{"subject":str,"attribute":str}}]}}]}}
Rules: short snake_case attributes; prefer these known attributes: {known_attributes};
known subjects: {known_subjects}; keep values minimal; if the text states a date
or "since/as of/moved to/until", set effective_date relative to {observed_at};
one fact per claim.
Text: {text}"""


class ExtractionError(ValueError):
    """A claim failed validation."""


@dataclass(frozen=True)
class Extraction:
    claims: tuple[Claim, ...]
    mode: str                           # "llm" | "rules"
    skipped: tuple[str, ...] = ()       # sentences or entries that could not be turned into claims
    fallback_reason: str | None = None  # why the LLM path was abandoned, if it was


# -- structured form ---------------------------------------------------------------

def _text(name: str, v) -> str:
    if not isinstance(v, str) or not v.strip():
        raise ExtractionError(f"{name} is required (got {v!r})")
    return v.strip()


def _dependency(dep) -> dict:
    if not isinstance(dep, dict):
        raise ExtractionError(f"depends_on entries must be objects, got {dep!r}")
    out = {"subject": _text("depends_on subject", dep.get("subject")),
           "attribute": _text("depends_on attribute", dep.get("attribute"))}
    ctx = dep.get("context")
    if isinstance(ctx, str) and ctx.strip():
        out["context"] = ctx.strip()
    return out


def from_structured(subject, attribute, value, source, *, context=None, date=None,
                    raw_text: str = "", depends_on=()) -> Claim:
    """Validate form input and build a Claim. Raises ExtractionError naming the bad field."""
    ctx = context.strip() if isinstance(context, str) and context.strip() else None
    when = None
    if date is not None and not (isinstance(date, str) and not date.strip()):
        try:
            when = temporal.check_date(date.strip() if isinstance(date, str) else date)
        except ValueError as e:
            raise ExtractionError(f"bad date: {e}") from e
    if depends_on is None or isinstance(depends_on, (str, dict)):
        raise ExtractionError("depends_on must be a list of {subject, attribute} objects")
    try:
        deps = tuple(_dependency(d) for d in depends_on)
    except ExtractionError as e:
        raise ExtractionError(f"depends_on: {e}") from e
    return Claim(subject=_text("subject", subject), attribute=_text("attribute", attribute),
                 value=_text("value", value), source=_text("source", source), context=ctx,
                 effective_date=when, raw_text=raw_text or "", depends_on=deps)


# -- rule-based fallback -----------------------------------------------------------

_NUM = r"\d+(?:\.\d+)*"
_MONTHS = {"january", "february", "march", "april", "may", "june", "july", "august",
           "september", "october", "november", "december"}
_NOT_SUBJECT_PREFIX = {"mid", "re", "non", "pre", "post", "e", "co", "up", "down", "end", "as",
                       "out", "well", "long", "real", "self", "so"}
_CONTEXT_RE = re.compile(r"(?<![\w-])(" + "|".join(sorted(config.CONTEXT_ALIASES, key=len, reverse=True)) + r")(?![\w-])", re.I)
_SUBJECT_RE = re.compile(r"(?<![\w-])[a-z][a-z0-9]*(?:-[a-z0-9]+)+(?![\w-])", re.I)
_TEAM_RE = re.compile(r"\b(?:we|our|us|the team|team)\b", re.I)
_ISO_RE = re.compile(r"(?<![\d-])\d{4}-\d{2}-\d{2}(?![\d-])")
_CHAT = ("slack", "discord", "microsoft teams", "teams", "mattermost", "telegram", "zoom", "whatsapp")
_DB = r"(?:postgres(?:ql)?|sqlite|mysql|mariadb|mongodb|redis|mssql|oracle)"

# (attribute, regex, take_all, template). The template formats the regex groups; None means the
# value is the matched text itself. Order matters: the wheel pattern must claim "Python 3.10" before
# the plain python-version pattern can.
_DETECTORS = [
    ("python_wheel_target",
     re.compile(rf"\bwheels?\b[^.]*?\bpython\s*({_NUM})", re.I), False, "{0}"),
    ("python_version",
     re.compile(rf"\b(?:python|py)(?:\s+version)?\s*(?:=|:|is|to|on)?\s*({_NUM})", re.I), False, "Python {0}"),
    ("os",
     re.compile(rf"\b(?:ubuntu|debian|centos|rhel|fedora|alpine|windows|macos)\s+{_NUM}", re.I), False, None),
    ("database",
     re.compile(rf"\b{_DB}(?:\s+{_NUM})?(?:\s+with\s+\w+)?", re.I), False, None),
    ("chat_tools",
     re.compile(r"\b(?:" + "|".join(_CHAT) + r")\b", re.I), True, None),
]
_DB_ATTR_GUARD = re.compile(r"\b(?:database|db|uses?|runs?|on|to|is)\b", re.I)


def _sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+|\n+", text.strip())
    return [p.strip() for p in parts if p.strip()]


def find_subject(sentence: str, known, attribute: str | None = None) -> str | None:
    """The first known subject named in the sentence; else a hyphenated identifier such as
    "billing-api"; else "team" for chat tools stated about 'we'. None if nothing is named."""
    best: tuple[int, str] | None = None
    for name in known:
        pat = r"(?<![\w-])" + r"[-\s_]+".join(re.escape(p) for p in re.split(r"[-\s_]+", name.strip())) + r"(?![\w-])"
        m = re.search(pat, sentence, re.I)
        if m and (best is None or m.start() < best[0]):
            best = (m.start(), name)
    if best:
        return best[1]
    for m in _SUBJECT_RE.finditer(sentence):
        parts = m.group(0).lower().split("-")
        if parts[0] in _NOT_SUBJECT_PREFIX or any(p in _MONTHS for p in parts):
            continue
        return m.group(0)
    if attribute == "chat_tools" and _TEAM_RE.search(sentence):
        return "team"
    return None


def _date(sentence: str, now: str) -> str | None:
    for m in _ISO_RE.finditer(sentence):
        try:
            return temporal.check_date(m.group(0))
        except ValueError:
            continue
    if re.search(r"\btoday\b", sentence, re.I):
        return now
    if re.search(r"\byesterday\b", sentence, re.I):
        return (temporal._dt.date.fromisoformat(now) - temporal._dt.timedelta(days=1)).isoformat()
    return None


def _value(attribute: str, fmt: str | None, m: re.Match) -> str:
    v = " ".join((fmt.format(*m.groups()) if fmt else m.group(0)).split())
    if attribute == "chat_tools":
        v = v.title()
    return v


def extract_rules(text: str, source: str, *, now: str, known_subjects=()) -> Extraction:
    """Deterministic extraction for simple sentences. Unreadable sentences go to `skipped`."""
    temporal.check_date(now)
    known = [s for s in known_subjects if s and s.strip()]
    claims: list[Claim] = []
    skipped: list[str] = []
    for sentence in _sentences(text):
        found: list[Claim] = []
        taken: list[tuple[int, int]] = []
        for attribute, rx, take_all, fmt in _DETECTORS:
            # a span already claimed by an earlier detector (e.g. the wheel's Python version)
            # cannot be claimed again
            hits = [m for m in rx.finditer(sentence)
                    if not any(a < m.end() and m.start() < b for a, b in taken)]
            if not hits:
                continue
            if attribute == "database" and not _DB_ATTR_GUARD.search(sentence):
                continue
            subject = find_subject(sentence, known, attribute)
            if subject is None:
                continue
            ctx_m = _CONTEXT_RE.search(sentence)
            context = config.CONTEXT_ALIASES[ctx_m.group(1).lower()] if ctx_m else None
            when = _date(sentence, now)
            for m in (hits if take_all else hits[:1]):
                taken.append(m.span())
                value = _value(attribute, fmt, m)
                found.append(from_structured(subject, attribute, value, source, context=context,
                                             date=when, raw_text=sentence))
        if found:
            claims.extend(found)
        else:
            skipped.append(sentence)
    return Extraction(tuple(claims), "rules", tuple(skipped))


# -- LLM path ----------------------------------------------------------------------

def _from_llm_entry(entry, source: str, text: str) -> Claim:
    if not isinstance(entry, dict):
        raise ExtractionError(f"fact must be an object, got {entry!r}")
    value = entry.get("value")
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        value = str(value)
    return from_structured(entry.get("subject"), entry.get("attribute"), value, source,
                           context=entry.get("context"), date=entry.get("effective_date"),
                           raw_text=text, depends_on=entry.get("depends_on") or ())


def _extract_llm(text: str, source: str, now: str, llm: LLM, subjects, attributes) -> Extraction:
    prompt = EXTRACTION_PROMPT.format(
        known_attributes=", ".join(attributes) or "(none)",
        known_subjects=", ".join(subjects) or "(none)", observed_at=now, text=text)
    data = llm.call_json(prompt)
    facts = data.get("facts")
    if not isinstance(facts, list):
        raise LLMError(f"model answer has no 'facts' list: {str(data)[:80]}")
    claims, rejected = [], []
    for entry in facts:
        try:
            claims.append(_from_llm_entry(entry, source, text))
        except ExtractionError as e:
            rejected.append(f"{entry!r}: {e}")
    if facts and not claims:
        raise LLMError(f"every fact in the model answer was invalid ({rejected[0]})")
    return Extraction(tuple(claims), "llm", tuple(rejected))


def extract(text: str, source: str, *, now: str, llm: LLM | None = None,
            known_subjects=(), known_attributes=None) -> Extraction:
    """LLM extraction when a model is available, otherwise (or on any failure) the rules."""
    temporal.check_date(now)
    subjects = [s for s in known_subjects if s]
    attributes = list(config.ATTRIBUTES if known_attributes is None else known_attributes)
    if llm is None or not llm.available:
        return extract_rules(text, source, now=now, known_subjects=subjects)
    try:
        return _extract_llm(text, source, now, llm, subjects, attributes)
    except LLMError as e:       # includes LLMUnavailable
        res = extract_rules(text, source, now=now, known_subjects=subjects)
        reason = f"LLM unavailable: {e}" if isinstance(e, LLMUnavailable) else str(e)
        return Extraction(res.claims, "rules", res.skipped, reason)
