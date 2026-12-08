# MemoryMesh: Conflict-Aware Long-Term AI Memory

**Hackathon:** SpectoV National Hackathon (SNH'26), AI Track, Challenge SNH-AI-03
**Mode:** Individual (the rules allow individual entries only), one-day build (about 12 working hours)
**Repo:** `github.com/architbhuta/memorymesh` (private until submission)
**Deadline:** end of day 2026-12-08, as told by the participant. The site lists 6 Dec 2026 with no time or timezone, so confirm with the organisers (support@spectov.in).

---

## 0. What we must hand in (from the rules and submission page)

| Deliverable | Notes |
|---|---|
| GitHub repo link | Public at submission time. Check the link in an incognito window. |
| PPT (Google Drive link, PDF or slides, "anyone with link can view") | Format guide is at `snh.hiringspectov.com/submission/format/`. Read it before building the deck. |
| Demo video | 5 minutes at most. Target is about 3 minutes. |
| Form fields | Registration ID, Project ID, name, email, mobile, problem statement, proposed solution, technologies used |
| Disclosure | The rules require disclosing significant third-party technologies, APIs, models and datasets. This goes in the README section "Technologies used". |

**Judging weights, and where we earn each:**

| Criterion | Weight | How we earn it |
|---|---|---|
| Technical Implementation | 25% | Deterministic rules engine plus LLM for the gray zone, a valid-time model, tests, and a golden demo check |
| Innovation & Originality | 20% | Timeline insertion (out-of-order facts), trust-gated disputes, and dependency staleness |
| Problem Solving & Impact | 20% | Headline number: baseline vs MemoryMesh accuracy on the same questions |
| User Experience | 15% | Step-through demo, status badges, timeline, and explanations for every answer |
| Scalability & Feasibility | 10% | The LLM is called only on gray-zone conflicts, slots are indexed, and the move from SQLite to Postgres is simple |
| Presentation & Demo | 10% | Scripted video and deck |

"An idea without a functional implementation may receive limited consideration", so the working demo comes first.

## 1. The problem in one paragraph

Standard AI memory (a vector store plus retrieval) stores facts and fetches them by similarity. It does not know that "server uses Python 3.10" became wrong when "server moved to Python 3.12" arrived, so it returns both, or the wrong one. MemoryMesh decides, for every new piece of information, whether to **replace, modify, coexist with, or reject** an existing memory. It tracks when each fact was true, where it came from, how much to trust it, what it contradicts, and what depends on it.

## 2. Required outputs (from the brief) and how we cover them

| Required | Our component | File |
|---|---|---|
| Memory graph | SQLite tables for facts, links and dependencies, rendered as a Graphviz DOT graph | `store.py`, `graph.py` |
| Contradiction engine | Ordered deterministic rules, with the LLM consulted only for gray-zone relations, and rules validating its output | `engine.py` |
| Temporal reasoning | Valid-time intervals, timeline insertion, and `as_of(date)` queries | `temporal.py` |
| Provenance tracker | Source registry with trust, many sources per fact, and noisy-OR confidence | `provenance.py` |
| Context-aware retrieval | Structured query parsing, slot lookup filtered by context and date, and explained answers | `query.py`, `retrieval.py` |
| Demo with conflicting information | Scripted dataset with expected decisions, a step-through Streamlit UI, and a baseline comparison | `data/`, `app.py`, `baseline/` |

**Core, not stretch.** The demo and video depend on these two:
- **Dependency propagation**: when a fact is replaced, its dependents get flagged as stale.
- **Baseline comparison**: naive memory vs MemoryMesh on the same questions. This is the headline number.

## 3. Scope (what we are NOT building)

- No custom ML training and no embeddings. Matching uses normalization, an alias dict and `difflib`.
- No auth, multi-user support, external vector DB or production deployment.
- No bitemporal "what did the system believe on date X" queries. This is future work, and `observed_at` is stored so it stays possible.
- No retraction ("we no longer use Slack"). This is future work.
- No confidence decay over time. This is future work.

## 4. Architecture

```
 raw text ─► 1. Extractor (LLM, or a structured form when no key) ─► fact(s)
                         │
                         ▼
             2. Normalizer: subject/attribute aliases, value normalization,
                attribute cardinality (single | multi)
                         │
                         ▼
             3. Slot lookup: facts with same (subject, attribute, context),
                plus same (subject, attribute) in other contexts
                         │
                         ▼
             4. Decision rules R1..R7 (deterministic, ordered)
                └─ gray zone only ─► LLM relation check (validated by rules)
                         │
                         ▼
             5. Apply: timeline insert / close / dispute / corroborate
                         │                 │
                         ▼                 ▼
             6. Store (SQLite)     7. Dependency check ─► stale flags
                         │
                         ▼
             8. Ask: query parser ─► slot lookup (now / as_of / history /
                stale / disputed) ─► templated answer with provenance
                         │
                         ▼
             9. Streamlit UI  +  baseline comparison
```

Design principle for the pitch: **deterministic where it can be, model where it must be.** Every decision records which rule fired and whether the LLM was used.

## 5. Data model (SQLite)

A **slot** is `(subject, attribute, context)`. A single-valued slot is a timeline with at most one ACTIVE fact. A multi-valued slot can hold several ACTIVE facts. A missing context is stored as `"global"`.

### `sources`
| column | type | notes |
|---|---|---|
| id | INTEGER PK | |
| name | TEXT UNIQUE | e.g. "ops-runbook", "migration-notice", "slack-random" |
| kind | TEXT | document / chat / sensor / human |
| trust | REAL | 0.0 to 1.0. The default depends on kind: document 0.9, sensor 0.85, human 0.7, chat 0.4 |

### `facts`
| column | type | notes |
|---|---|---|
| id | INTEGER PK | |
| subject | TEXT | normalized, e.g. "prod-server-1" |
| attribute | TEXT | normalized, e.g. "python_version" |
| context | TEXT | default "global" |
| value | TEXT | as stated, e.g. "Python 3.12" |
| value_norm | TEXT | normalized for comparison, e.g. "3.12" |
| raw_text | TEXT | original sentence |
| valid_from | TEXT (ISO date) | effective date, or `observed_at` when no date is given |
| valid_to | TEXT (ISO date), nullable | NULL means open-ended. Intervals are half-open: `[from, to)` |
| status | TEXT | ACTIVE / HISTORICAL / DISPUTED |
| confidence | REAL | noisy-OR of the attached sources' trust (§6.5) |
| stale_reason | TEXT, nullable | non-NULL means flagged by dependency propagation. The status stays as it is. |
| observed_at | TEXT (ISO date) | the simulated clock: when the system learned the fact |

Index: `(subject, attribute, context, status)`.

### `fact_sources` (provenance; many sources per fact)
| column | type | notes |
|---|---|---|
| fact_id | INTEGER FK | |
| source_id | INTEGER FK | |
| observed_at | TEXT | |
| raw_text | TEXT | the wording this source used |
| PK | (fact_id, source_id) | the same source repeating itself does not count as corroboration |

### `links`
| column | type | notes |
|---|---|---|
| id | INTEGER PK | |
| from_fact | INTEGER FK | |
| to_fact | INTEGER FK | |
| type | TEXT | SUPERSEDES / REFINES / CONTRADICTS / PRECEDES |

### `dependencies`
| column | type | notes |
|---|---|---|
| id | INTEGER PK | |
| fact_id | INTEGER FK | the dependent fact, e.g. "billing-api pinned to py3.10 wheels" |
| dep_subject, dep_attribute, dep_context | TEXT | the key depended on, **not a fact id**, so the link survives replacement |
| assumed_value | TEXT | value_norm at the time, e.g. "3.10" |

### `decisions` (audit log)
| column | type | notes |
|---|---|---|
| id | INTEGER PK | |
| new_fact_id | INTEGER FK, nullable | NULL for a pure corroboration |
| existing_fact_id | INTEGER FK, nullable | |
| action | TEXT | ADD / REPLACE / MODIFY / COEXIST / REJECT |
| outcome | TEXT | the resulting state, e.g. "inserted HISTORICAL", "DISPUTED", "corroborated #4" |
| rule | TEXT | e.g. "R1-duplicate", "R6-trust-gap" |
| reason | TEXT | human-readable explanation |
| used_llm | INTEGER | 0 or 1 |
| created_at | TEXT | simulated clock |

Key design choice: **facts are never deleted.** Replacement closes `valid_to` and sets the status to HISTORICAL. That lets the system answer both "what is true now?" and "what was true in January?".

### Attribute registry (`config.py`, not a table)
```python
ATTRIBUTES = {
  "python_version": {"cardinality": "single", "aliases": ["py version", "python", "python_ver"]},
  "database":       {"cardinality": "single", "aliases": ["db", "db_engine"]},
  "chat_tools":     {"cardinality": "multi",  "aliases": ["messaging", "chat_tool"]},
  ...
}
```
Each attribute also has a `value_type` (`version` or `text`). Unknown attributes default to `single` and `text`. Subjects are slugified (lowercased, with spaces turned into `-`), and there is an alias map for them too. `data/demo_facts.json` repeats the registry so the dataset is self-contained, and a test asserts the two copies match.

## 6. Core algorithms

### 6.1 Extraction
With an LLM, free text becomes JSON as described in §11. With no key, the UI offers a **structured form** (subject, attribute, value, context, date, source). The scripted demo data ships **pre-structured** alongside its raw text, so the demo never depends on live extraction.

Normalization is deterministic:
- **Attributes:** lowercase, turn spaces and hyphens into `_`, then apply the alias map ("py version" becomes `python_version`).
- **Values:** lowercase, trim and collapse whitespace.
- **Version values:** only for `value_type: version`, extract `\d+(\.\d+)*` and drop trailing `.0` parts ("3.12.0" becomes "3.12"). Text values such as "Postgres 15.4 with pgvector" are never reduced to a number.

`tests/test_dataset.py` holds the reference implementation, and `normalize.py` must match it.

### 6.2 Slot lookup
For a new fact N in slot `(s, a, c)`:
- `same_slot` = facts in `(s, a, c)` with status ACTIVE, HISTORICAL or DISPUTED.
- `other_ctx` = ACTIVE facts in `(s, a, *)` where the context is not c.
- Fuzzy attribute matching: if `a` is not in the registry, compare it with `difflib` against the attributes already stored for subject `s`. A ratio of 0.85 or more is treated as the same attribute. A ratio from 0.6 to 0.85 is a gray zone: ask the LLM if it is available, otherwise treat it as a new attribute.

### 6.3 Decision rules (applied in this order)

R1 to R3 end the decision as soon as one matches. R4 only classifies the relation and does not end the decision. R5 to R7 then place the fact, and the first of them that matches wins.

| # | Rule | Condition | Action / outcome |
|---|---|---|---|
| R1 | Duplicate | Some fact in `same_slot` has the same `value_norm`, and N's date falls inside its interval (or it is ACTIVE) | **REJECT** (duplicate). Attach the source to the existing fact and recompute confidence. If that fact was DISPUTED, re-check R6 and promote it if it now passes. |
| R2 | Empty slot | `same_slot` is empty | **ADD**, or **COEXIST** if `other_ctx` is non-empty (different context, so both are true) |
| R3 | Multi-valued | Attribute cardinality is `multi` | **COEXIST** (insert as ACTIVE) |
| R4 | Relation | Single-valued slot with a different value. Compare with the fact covering N's date. | If the new tokens are a strict superset of the old tokens: **MODIFY**. Otherwise, if the LLM is available, it chooses REPLACE, MODIFY or COEXIST. Otherwise: **REPLACE**. |
| R5 | Out-of-order | `N.valid_from < active.valid_from` | **COEXIST (temporal)**. Insert N as HISTORICAL in the gap: `N.valid_to = successor.valid_from`, and truncate the predecessor to `valid_to = N.valid_from`. The ACTIVE fact never changes. Add a PRECEDES link. |
| R6 | Trust gap | The R4 result would close an ACTIVE fact (or, for an LLM COEXIST, sit beside it), and `trust(N) < confidence(active) - 0.3`, and N has a single source | **REJECT** from active memory. Store N as DISPUTED and add a CONTRADICTS link. The ACTIVE fact is unchanged. |
| R7 | Apply | Otherwise | REPLACE: close the old fact (`valid_to = N.valid_from`, HISTORICAL), insert N as ACTIVE, add SUPERSEDES. MODIFY: the same, but `value = merged_value` and the link is REFINES. |

**Rule labels** are stored in `decisions.rule` and used by the golden test:

| Label | Action |
|---|---|
| `R1-duplicate` | REJECT |
| `R2-empty-slot` | ADD |
| `R2-other-context` | COEXIST |
| `R3-multi-valued` | COEXIST |
| `R4-superset` | MODIFY (applied as in R7) |
| `R4-llm` | Whatever the LLM chose (applied as in R7) |
| `R5-out-of-order` | COEXIST |
| `R6-trust-gap` | REJECT |
| `R7-replace` | REPLACE |

Rules for LLM output:
- Its action must be one of REPLACE, MODIFY or COEXIST. Anything else falls back to REPLACE.
- R5 and R6 always run after it. The LLM can never overwrite newer facts with older ones, or override a trust gap.
- On malformed JSON, retry once, then use the rule default and log `used_llm=1, outcome="llm-fallback"`.

### 6.4 Temporal reasoning
- Intervals are half-open: `[valid_from, valid_to)`. A NULL `valid_to` means "until now".
- `as_of(s, a, c, date)` returns facts in the slot whose status is not DISPUTED and where `valid_from <= date < coalesce(valid_to, +inf)`.
- `during(s, a, c, start, end)` handles month and year questions. It returns every non-DISPUTED fact whose interval overlaps `[start, end)`, so "in January 2026" gives both 3.10 and 3.11.
- `timeline(s, a, c)` returns all facts in the slot ordered by `valid_from`. The UI marks DISPUTED facts in the timeline. The HISTORY answer leaves them out.
- A **simulated clock** is used everywhere. Every engine call takes `now`, and every demo record carries `observed_at`. No code reads the wall clock, so behaviour is deterministic.

### 6.5 Provenance and confidence
- `confidence = 1 - Π(1 - trust_i)` over the **distinct** sources attached to the fact (noisy-OR).
- Corroboration therefore always raises confidence and can never exceed 1. It is easy to explain on a slide.
- A DISPUTED fact that gains independent sources is promoted once it passes the R6 re-check (R1): its confidence is no longer below the ACTIVE fact's minus 0.3. Using the R6 line keeps corroboration monotonic: a source that would replace the ACTIVE fact on its own still does after a weak source said the same thing first.
- Answers show every source, with its trust and its wording.

### 6.6 Dependency propagation
- Each record can declare `depends_on: [{"subject", "attribute", "context"?}]`. The `assumed_value` is captured from the current ACTIVE value at insert time.
- After R7 **REPLACE** on key K: every dependency on K whose `assumed_value` differs from the new `value_norm` gets its fact's `stale_reason` set to "Depends on K, which changed from X to Y on DATE".
- MODIFY and R5 out-of-order inserts do **not** propagate, because the current value did not change. DISPUTED facts do not propagate either.
- UI: stale facts show a warning badge. There is an optional "Confirm still valid" button that clears the flag and updates `assumed_value`.

### 6.7 Ask: context-aware retrieval
1. **Parse** the question into `{intent, subject, attribute, context, date, range}`. A single day sets `date`. A month or year sets `range = [start, end)`. The intents are CURRENT, AS_OF, HISTORY, STALE, DISPUTED and SOURCES. The LLM is used when available. The fallback is keyword matching against the known subject and attribute aliases, plus a small date parser for "in January", "on 2026-01-20" and "last year".
2. **Look up** deterministically:
   - CURRENT returns the ACTIVE facts.
   - AS_OF uses `as_of()`, or `during()` when the question gives a range.
   - HISTORY returns the timeline without DISPUTED facts.
   - STALE and DISPUTED scan the status columns.
   - SOURCES lists the sources of the ACTIVE facts.
   - If no context is given and several contexts exist, answer for each context with labels: "production: 3.12; staging: 3.11".
3. **Answer** from a template. The result has two parts:
   - A short `answer`, for example "Python 3.12". The score is computed on this part.
   - A longer `explanation`, for example "Valid since 2026-03-01. Source: migration-notice (trust 0.9), corroborated by ops-runbook and monitoring-agent. Supersedes Python 3.11 (historical)."

   No LLM is needed to phrase answers.

### 6.8 Baseline
`baseline/naive_memory.py` is an append-only list of raw sentences. It retrieves the top-k sentences by keyword overlap with the question and returns every value found in them. The same ingestion order and the same questions are used for both systems.

**Metric:** each question in `demo_questions.json` has `expected` (values that must appear) and `forbidden` (values that must not appear, e.g. "3.10" for "what does prod run now?").
- An answer is correct when it contains everything in `expected` and nothing in `forbidden`.
- Matching is case-insensitive and on token boundaries, so "3.1" never matches "3.10".
- The same scorer is applied to both systems: MemoryMesh's short `answer`, and the baseline's joined top-k sentences.
- The baseline stores each sentence with its source name, so that provenance questions are a fair comparison.

## 7. Project structure

```
memorymesh/
├── README.md
├── PLAN.md
├── requirements.txt         # streamlit, httpx, python-dotenv, pytest (nothing else unless needed)
├── .env.example             # LLM_PROVIDER, LLM_BASE_URL, LLM_API_KEY, LLM_MODEL
├── app.py                   # Streamlit UI
├── memorymesh/
│   ├── __init__.py
│   ├── config.py            # thresholds, trust defaults, ATTRIBUTES registry, aliases
│   ├── llm.py               # call_json(prompt) -> dict; providers: none | replay | openai_compat
│   ├── models.py            # dataclasses: Fact, Decision, Source
│   ├── normalize.py         # subject/attribute/value normalization, cardinality
│   ├── store.py             # SQLite schema and CRUD
│   ├── extractor.py         # text -> structured facts (LLM), plus a passthrough for structured input
│   ├── engine.py            # slot lookup + rules R1..R7 + LLM gray zone
│   ├── temporal.py          # as_of, timeline, gap insertion
│   ├── provenance.py        # sources, noisy-OR confidence, corroboration
│   ├── deps.py              # dependency capture and stale propagation
│   ├── query.py             # question -> structured query (LLM or fallback)
│   ├── retrieval.py         # lookups + templated explained answers
│   └── graph.py             # DOT string for st.graphviz_chart
├── baseline/
│   └── naive_memory.py
├── data/
│   ├── demo_facts.json      # ordered records: raw_text, structured fact, source, observed_at, expected decision
│   ├── demo_questions.json  # question, as_of?, expected[], forbidden[]
│   └── llm_cache.json       # recorded LLM responses for replay mode (committed)
├── tests/
│   ├── conftest.py          # FakeLLM, fresh in-memory DB fixture
│   ├── test_normalize.py
│   ├── test_store.py
│   ├── test_engine.py       # one test per rule and per demo conflict type
│   ├── test_temporal.py
│   ├── test_provenance.py
│   ├── test_deps.py
│   ├── test_query.py
│   ├── test_retrieval.py
│   └── test_demo_golden.py  # full demo ingest: every decision matches expected; question accuracy
└── scripts/
    ├── run_demo.py          # ingest demo data and print decisions (--check exits non-zero on mismatch)
    └── compare_baseline.py  # prints the side-by-side table and the accuracy numbers
```

### LLM provider (no API key yet)
`llm.py` has one interface, `call_json(prompt) -> dict`, with three providers:
- `none`: the default. Rule fallbacks everywhere, and the structured-form ingest. **The whole demo and every test runs in this mode.**
- `replay`: serves responses from `data/llm_cache.json` keyed by prompt hash. It records new responses when a real provider is configured.
- `openai_compat`: plain `httpx` POST to `{LLM_BASE_URL}/chat/completions`. This one code path covers Google Gemini (free key from AI Studio, via its OpenAI-compatible endpoint), Groq (free tier) and local Ollama. Check the endpoint during setup.

Temperature 0. JSON mode where supported. Validate the result and retry once.

## 8. Demo dataset design

**Status: done.** The files are:
- `data/demo_facts.json`: 17 records, 6 sources, 3 subjects.
- `data/demo_questions.json`: 12 questions.
- `tests/test_dataset.py`: 27 consistency checks, verified with planted errors.

Each record carries `observed_at`, a source, a structured fact, `depends_on` where relevant, and an `expected` block with the action, rule, resulting status and referenced facts. The file also holds the expected `final_state` for every fact, plus the expected links and dependencies. The golden test compares the engine's results against all of this.

| Record | Type | Example | Expected |
|---|---|---|---|
| r01 | Initial | 2025-11-01, ops-runbook: "prod-server-1 runs Python 3.10" | ADD (R2) |
| r03 | Dependency | "billing-api is pinned to wheels built for Python 3.10" depends on `prod-server-1.python_version` | ADD. Becomes stale at r09. |
| r05 | Different context | billing-api database: production "Postgres" vs staging "SQLite" | COEXIST (R2-other-context) |
| r07 | Additive | "Team uses Slack", then "also Discord" | COEXIST (R3) |
| r08 | Refinement | "Postgres", then "Postgres 15.4 with pgvector" | MODIFY (R4-superset) |
| r09 | Plain supersession | 2026-03-01, migration-notice: "moved to Python 3.12" | REPLACE (R7). 3.10 becomes HISTORICAL and r03 becomes stale. |
| r10 | Supersession (text value) | Ubuntu 22.04, then 24.04 | REPLACE (R7), not MODIFY |
| r11 | Duplicate (via alias) | ops-runbook, "py version is 3.12" | REJECT (R1). r09 confidence goes from 0.9 to 0.99. |
| r12 | Same-source repeat | team-lead says Slack again | REJECT (R1). Confidence stays at 0.7. |
| r13 | Out-of-order | Observed 2026-04-10: "3.11 trial from mid-January" (effective 2026-01-15) | COEXIST (R5). Inserted HISTORICAL as [01-15, 03-01), and r01 truncated to end 01-15. |
| r14 | Historical duplicate | monitoring-agent: "3.10 on 2025-12-01" | REJECT (R1), corroborates the HISTORICAL fact r01 |
| r15 | Low-trust contradiction | slack-random: "python 3.8 now lol" | REJECT (R6). Stored as DISPUTED with a CONTRADICTS link. |
| r16 | Duplicate (normalization) | Heartbeat "python=3.12.0" | REJECT (R1). r09 confidence reaches 0.9985. |
| r17 | Moderate-trust replace | team-lead (0.7) replaces staging SQLite (0.85) | REPLACE (R7). The gap is too small for R6. |

There are 12 questions: current, as-of a day, as-of a month (two of them, one spanning a change), history, stale, disputed, database with and without a context, chat tools, OS, and sources.

## 9. UI plan (Streamlit, single page)

**Sidebar:**
- LLM mode indicator (none / replay / live)
- **Reset DB**
- **Demo step-through**: "Next step" ingests one scripted record and shows its decision. This is what the video uses.
- "Load all"

**Tabs:**
1. **Ingest**: a free-text box when the LLM is live, and the structured form always. The result card shows the action badge, rule, reason and the facts affected.
2. **Timeline**: pick a subject, attribute and context, and see a vertical timeline of values with intervals. Historical entries are greyed out, disputed ones are red, and stale ones get a warning badge.
3. **Ask**: a question box with an optional "as of" date. It shows the answer, supporting facts, sources with trust, confidence, and the explanation.
4. **Graph**: `st.graphviz_chart` of facts and links (SUPERSEDES, REFINES, CONTRADICTS, PRECEDES, DEPENDS_ON). This is the first thing to cut if time runs short.
5. **Decision log**: a table of every decision with action, rule, reason and whether the LLM was used.
6. **Compare**: the baseline vs MemoryMesh table for the demo questions, with the accuracy metric at the top.

Streamlit notes:
- Open the DB connection with `st.cache_resource` and `check_same_thread=False`.
- Keep all state in SQLite plus `st.session_state["demo_step"]`.

## 10. Schedule (about 12 working hours, relative to start)

Every row follows the loop: **plan, then build, then test (written alongside the code), then verify (run the tests and the golden check), then commit.** A row is not done until its tests pass.

| Hours | Task | Model | Done when |
|---|---|---|---|
| 0:00 to 0:30 | Setup: venv, requirements, `config.py`, `llm.py` (none/replay/openai_compat), pytest + FakeLLM | Sonnet | `pytest` runs, `llm.call_json` works in none and fake modes |
| 0:30 to 1:30 | `demo_facts.json` and `demo_questions.json`, with expected decisions | **Opus** | Done: 17 records, 12 questions, every rule exercised, 27 consistency tests green |
| 1:30 to 2:15 | `normalize.py` and `store.py` with tests | Sonnet | CRUD, slot queries, normalization tests green |
| 2:15 to 4:15 | `engine.py` (R1 to R7) and `temporal.py` with tests | **Opus** | One passing test per rule, `as_of` and gap insertion correct |
| 4:15 to 5:00 | `provenance.py` and `deps.py` with tests | Sonnet | Noisy-OR, promotion and stale propagation tests green |
| 5:00 to 5:45 | `extractor.py` and `query.py` (LLM and fallback) with tests | Sonnet | The fallback parser handles every demo question |
| **5:45 checkpoint** | `scripts/run_demo.py --check` | | Every demo decision matches expected. Ugly but working. |
| 5:45 to 6:45 | `retrieval.py`, baseline, `compare_baseline.py`, `test_demo_golden.py` | Sonnet | Accuracy numbers printed. MemoryMesh scores 12/12 (at least 11/12). |
| 6:45 to 8:45 | `app.py`: all tabs, step-through, badges | Sonnet | Clickable demo, checked by running it |
| 8:45 to 9:15 | Buffer: bug fixes only | | |
| **9:15 feature freeze** | | | |
| 9:15 to 9:45 | Review pass over rules, tests and the checklist | **Opus** | No open correctness issues |
| 9:45 to 10:45 | README (architecture, setup, screenshots, technologies used, future work) and deck (follow the format page) | Sonnet | README done, deck uploaded to Drive, link set to "anyone with link" |
| 10:45 to 12:00 | Record the video (3 minutes or less, one retake allowed), make the repo public, test all links in incognito, submit the form | | Submitted |

**Cut list, in this order, if behind at the checkpoint:**
1. Graph tab
2. "Confirm still valid" button
3. DISPUTED promotion
4. Live free-text extraction (keep the structured form)
5. UI polish

**Never cut:** the rules engine, temporal reasoning, the stale flags or the baseline comparison.

## 11. LLM prompts (used only when a provider is configured)

### Extraction prompt
```
You extract structured facts from text. Return ONLY JSON:
{"facts":[{"subject":str,"attribute":str,"value":str,"context":str|null,
"effective_date":"YYYY-MM-DD"|null,
"depends_on":[{"subject":str,"attribute":str}]}]}
Rules: short snake_case attributes; prefer these known attributes: {known_attributes};
known subjects: {known_subjects}; keep values minimal; if the text states a date
or "since/as of/moved to/until", set effective_date relative to {observed_at};
one fact per claim.
Text: {text}
```

### Relation prompt (only in the R4 gray zone)
```
Both facts describe the same subject and attribute. Is the NEW value a
REPLACE (old no longer true), MODIFY (refines/corrects old; give merged_value),
or COEXIST (both true at once)? Dates and trust are handled elsewhere; judge
only the meaning of the values. Return ONLY JSON:
{"action":"REPLACE"|"MODIFY"|"COEXIST","reason":str,"merged_value":str|null}
OLD: {old_value}   NEW: {new_value}   ATTRIBUTE: {attribute}
```

### Query prompt
```
Parse the question into JSON:
{"intent":"CURRENT"|"AS_OF"|"HISTORY"|"STALE"|"DISPUTED"|"SOURCES",
 "subject":str|null,"attribute":str|null,"context":str|null,"date":"YYYY-MM-DD"|null}
Known subjects: {known_subjects}. Known attributes: {known_attributes}. Today: {now}.
Question: {question}
```

## 12. Testing and evaluation

- **Side by side:** each module's tests are written in the same step as the module (§10). All tests run with `LLM_PROVIDER=none` or with FakeLLM, so they are deterministic and offline.
- **Unit tests:** one test per rule R1 to R7. Each asserts the action, the rule and the resulting statuses and intervals of every affected fact.
- **Golden test:** `test_demo_golden.py` ingests the full demo. It asserts every decision matches `expected`, and that MemoryMesh scores at least 11 of 12 on the questions while the baseline scores lower.
- **Failure cases handled on purpose:** malformed LLM JSON (retry, then rule default), unknown attributes (fuzzy match or new attribute), facts with no date (use `observed_at`), questions that fail to parse ("I couldn't tell which subject; known subjects are ...").

## 13. Risks and mitigations

| Risk | Mitigation |
|---|---|
| No API key, or rate limits | The `none` mode runs the full demo. `replay` serves recorded responses. A free Gemini or Groq key is optional. |
| LLM gives inconsistent decisions | The LLM only judges value meaning in the gray zone. The rules own dates, trust and duplicates, and tests lock behaviour. |
| Attribute names don't match | Alias registry plus `difflib`, with the LLM only in the 0.6 to 0.85 band |
| UI eats too much time | Streamlit built-ins and Graphviz (no pyvis). The graph tab is cut first. |
| Running out of time | The 5:45 checkpoint, a strict freeze at 9:15 and the cut list |
| Deadline ambiguity | Confirm with the organisers. Keep the repo pushed after every green step so something is always submittable. |

## 14. Submission checklist

- [ ] Confirm the deadline and time with the organisers, and that the form is still open
- [ ] README: problem, architecture diagram, rules table, setup and run steps, screenshots, "Technologies used" disclosure, built vs future work
- [ ] `requirements.txt` and `.env.example` (no real keys committed)
- [ ] `pytest` green, and `scripts/run_demo.py --check` green
- [ ] The demo step-through works from a fresh clone (`pip install -r requirements.txt && streamlit run app.py`)
- [ ] Deck in the required format, uploaded to Drive, link set to "anyone with link can view"
- [ ] Video of 5 minutes or less (target 3), uploaded, link viewable
- [ ] Repo made public, all links checked in an incognito window
- [ ] Form submitted with the Registration ID and Project ID

## 15. Demo storyline (video, about 3 minutes)

1. **Problem (20s):** the naive memory answers "what Python does prod run?" with "3.10 and 3.12".
2. **Supersession (30s):** step through the 3.12 migration notice and show the REPLACE badge, rule R7 and its reason. 3.10 turns historical in the timeline.
3. **Dependency (20s):** billing-api is now flagged as stale, with its reason.
4. **Time travel (30s):** the out-of-order "3.11 trial in January" record is inserted into the gap. Then ask "What did prod run on 2026-01-20?" (3.11), "in December 2025?" (3.10), and "now?" (3.12).
5. **Conflicts (40s):**
   - A duplicate from a second source: REJECT, and confidence goes from 0.9 to 0.99.
   - A low-trust chat message saying 3.8: disputed, and the active fact stays.
   - billing-api database in production vs staging: coexists by context.
   - Postgres becomes Postgres 15.4 with pgvector: MODIFY.
   - Ask "What did prod run in January 2026?" and get both 3.10 and 3.11, each with its dates.
6. **Result (20s):** the compare tab, baseline x/10 vs MemoryMesh y/10, plus the decision log showing how few calls needed the LLM.
