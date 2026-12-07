# MemoryMesh: Conflict-Aware Long-Term AI Memory

**Hackathon:** Spectov SNH'26, AI Track, Challenge SNH-AI-03
**Mode:** Solo, one-day build (about 12 working hours)
**Folder name:** `memorymesh` (repo/submission name: `snh26-ai-03-memorymesh`)

---

## 1. The problem in one paragraph

Standard AI memory (vector store plus retrieval) stores facts and fetches them by similarity. It does not know that "server uses Python 3.10" became wrong when "server moved to Python 3.12" arrived. It returns both, or the wrong one. MemoryMesh decides, for every new piece of information, whether to **replace, modify, coexist with, or reject** an existing memory. It tracks when each fact was true, where it came from, how much to trust it, what it contradicts, and what depends on it.

## 2. Required outputs (from the brief) and how we cover them

| Required | Our component | File |
|---|---|---|
| Memory graph | SQLite tables for facts and links, plus a NetworkX view | `store.py`, `graph.py` |
| Contradiction engine | Candidate lookup, then LLM decision (REPLACE/MODIFY/COEXIST/REJECT) with rule-based guards | `engine.py` |
| Temporal reasoning | `valid_from` / `valid_to`, historical status, `as_of(date)` queries | `temporal.py` |
| Provenance tracker | Source registry with trust scores, per-fact source links | `provenance.py` |
| Context-aware retrieval | Ranked retrieval on relevance, recency, confidence, context tag | `retrieval.py` |
| Demo with conflicting information | Scripted dataset of about 20 conflicting facts and a Streamlit UI | `data/demo_facts.json`, `app.py` |

**Stretch goals (only if the core works by hour 7):**
1. Dependency propagation: when a fact changes, flag dependent facts as possibly stale.
2. Baseline comparison against a naive memory (side-by-side answers).

## 3. Scope (what we are NOT building)

- No custom ML training.
- No auth or multi-user support.
- No external vector DB. We use SQLite plus simple matching (keyword and optional small embeddings).
- No production deployment. Local Streamlit app and a demo video.

These go under "Future work" in the README.

## 4. Architecture

```
            +---------------------------+
 raw text ->|  1. Extractor (LLM)       |-> structured fact(s)
            +-------------+-------------+
                          |
            +-------------v-------------+
            |  2. Candidate finder      |  same subject + attribute (+ fuzzy)
            +-------------+-------------+
                          |
            +-------------v-------------+
            |  3. Contradiction engine  |  LLM decision + rule guards
            |  REPLACE/MODIFY/COEXIST/  |
            |  REJECT                   |
            +-------------+-------------+
                          |
            +-------------v-------------+
            |  4. Memory store          |  facts, links, provenance, events
            |  (SQLite + graph view)    |
            +------+------------+-------+
                   |            |
        +----------v--+    +----v-----------------+
        | 5. Temporal |    | 6. Dependency        |  (stretch)
        |  reasoning  |    |    propagation       |
        +----------+--+    +----+-----------------+
                   |            |
            +------v------------v------+
            |  7. Retrieval + answer    |-> "ask" panel with explanation
            +---------------------------+
                          |
                    8. Streamlit UI
```

## 5. Data model (SQLite)

### `sources`
| column | type | notes |
|---|---|---|
| id | INTEGER PK | |
| name | TEXT | e.g. "ops-runbook", "slack-message", "user-claim" |
| kind | TEXT | document / chat / sensor / human |
| trust | REAL | 0.0 to 1.0, default per kind |

### `facts`
| column | type | notes |
|---|---|---|
| id | INTEGER PK | |
| subject | TEXT | normalized entity, e.g. "prod-server-1" |
| attribute | TEXT | normalized, e.g. "python_version" |
| value | TEXT | e.g. "3.12" |
| raw_text | TEXT | original sentence |
| context | TEXT | tag such as "production", "staging", "project-x" |
| valid_from | TEXT (ISO) | when the fact became true |
| valid_to | TEXT (ISO, nullable) | NULL means still valid |
| status | TEXT | ACTIVE / HISTORICAL / REJECTED / DISPUTED / STALE |
| confidence | REAL | 0.0 to 1.0 |
| source_id | INTEGER FK | provenance |
| ingested_at | TEXT (ISO) | when the system learned it |

### `links`
| column | type | notes |
|---|---|---|
| id | INTEGER PK | |
| from_fact | INTEGER FK | |
| to_fact | INTEGER FK | |
| type | TEXT | SUPERSEDES / CONTRADICTS / REFINES / DEPENDS_ON |

### `decisions` (audit log)
| column | type | notes |
|---|---|---|
| id | INTEGER PK | |
| new_fact_id | INTEGER FK | |
| existing_fact_id | INTEGER FK (nullable) | |
| action | TEXT | REPLACE / MODIFY / COEXIST / REJECT |
| reason | TEXT | LLM explanation |
| model_confidence | REAL | |
| created_at | TEXT | |

Key design choice: **facts are never deleted.** Replacement sets `valid_to` and status to HISTORICAL, so the system can answer both "what is true now?" and "what was true in March?".

## 6. Core algorithms

### 6.1 Extraction
Input: free-form sentence plus metadata (source, timestamp, context).
LLM prompt returns JSON:

```json
{
  "facts": [
    {
      "subject": "prod-server-1",
      "attribute": "python_version",
      "value": "3.12",
      "context": "production",
      "effective_date": "2026-03-01",
      "depends_on": ["service:billing-api"]
    }
  ]
}
```

Normalization rules (keep them deterministic where possible): lowercase, strip whitespace, map known aliases ("py version" to "python_version") using a small alias dict that the LLM extends.

### 6.2 Candidate finder
For a new fact, fetch existing facts where:
1. Same subject AND same attribute (exact), or
2. Same subject AND attribute similarity above a threshold (fuzzy), or
3. Same context AND value-overlap on key tokens.

Only ACTIVE or DISPUTED facts are candidates. Cap at 5 candidates to keep prompts small.

### 6.3 Contradiction engine
For each (new fact, candidate) pair, ask the LLM for a decision.

**Decision definitions (put these in the prompt):**
- **REPLACE:** the new fact makes the old one no longer true (same attribute, newer or more trusted).
- **MODIFY:** the new fact refines or corrects part of the old one (merge into a new combined fact, old becomes historical).
- **COEXIST:** both can be true (different context, different scope, or additive like a list of tags).
- **REJECT:** the new fact should not enter active memory (older than the existing one, lower trust with no corroboration, or duplicate).

**Rule-based guards applied after the LLM answers (these override the model):**
1. If the new fact's `effective_date` is **older** than the existing fact's `valid_from`, never REPLACE. Choose REJECT, or insert as HISTORICAL with correct validity range.
2. If the new fact is an exact duplicate (same subject, attribute, value), reject it and boost the existing fact's confidence by a small amount (corroboration).
3. If the new source's trust is much lower than the existing one's and there is no corroboration, mark the pair DISPUTED instead of replacing.
4. Different `context` values mean the default is COEXIST.

**Output JSON:**
```json
{
  "action": "REPLACE",
  "reason": "Same server and attribute; newer migration notice supersedes 3.10.",
  "confidence": 0.9,
  "merged_value": null
}
```

### 6.4 Temporal reasoning
- REPLACE: set old `valid_to = new.valid_from`, old status = HISTORICAL, add a SUPERSEDES link.
- `as_of(subject, attribute, date)`: return the fact where `valid_from <= date < valid_to` (or `valid_to IS NULL`).
- Timeline view per subject and attribute, ordered by `valid_from`.
- Confidence decay for time-sensitive attributes: `confidence_eff = confidence * decay^(age_in_days / half_life)`. Keep it optional and per attribute type.

### 6.5 Provenance and confidence
- Each fact carries `source_id` and the source's trust.
- Effective confidence = `0.5 * source_trust + 0.3 * model_confidence + 0.2 * corroboration_score`.
- Corroboration score rises with each independent source repeating the same value.
- Contradicted facts lose confidence in proportion to the strength of the opposing evidence.

### 6.6 Context-aware retrieval
Score each candidate fact for a query:

```
score = 0.40 * relevance        (keyword / embedding match to query)
      + 0.25 * confidence_eff
      + 0.20 * recency
      + 0.15 * context_match    (query context tag vs fact context)
```

Return the top-k with explanations such as "Current (valid since 2026-03-01), source: ops-runbook, supersedes Python 3.10 (historical)". Queries can pass `as_of` for a time-travel answer.

### 6.7 Dependency propagation (stretch)
- Extractor emits `depends_on` references (for example, "billing-api pinned to wheel built for py3.10" depends on `prod-server-1.python_version`).
- When a fact is REPLACED or MODIFIED, walk `DEPENDS_ON` links to dependents and set their status to STALE with a note: "Depends on X, which changed from 3.10 to 3.12."
- The UI shows stale facts with a warning badge so users can confirm or update them.

### 6.8 Baseline for comparison (stretch)
`baseline.py`: naive memory that appends every fact and retrieves the top-k by keyword. Run the same ingestion script and the same questions through both. Output a table:

| Question | Naive memory | MemoryMesh | Correct? |
|---|---|---|---|
| What Python does prod-server-1 use? | "3.10 and 3.12" | "3.12 (since Mar 2026)" | Yes |

## 7. Project structure

```
memorymesh/
├── README.md
├── PLAN.md                  # this file
├── requirements.txt
├── .env.example             # LLM_API_KEY, LLM_MODEL
├── app.py                   # Streamlit UI
├── memorymesh/
│   ├── __init__.py
│   ├── config.py            # constants, thresholds, weights
│   ├── llm.py               # single wrapper: call_json(prompt) -> dict
│   ├── models.py            # dataclasses: Fact, Decision, Source
│   ├── store.py             # SQLite schema and CRUD
│   ├── extractor.py         # text -> structured facts
│   ├── engine.py            # candidate finder + contradiction decisions + guards
│   ├── temporal.py          # as_of, timelines, decay
│   ├── provenance.py        # source trust, corroboration
│   ├── retrieval.py         # ranked retrieval + explanations
│   ├── deps.py              # dependency propagation (stretch)
│   └── graph.py             # NetworkX/pyvis graph builder for the UI
├── baseline/
│   └── naive_memory.py
├── data/
│   ├── demo_facts.json      # scripted conflicting inputs
│   └── demo_questions.json  # questions plus expected answers
├── tests/
│   ├── test_engine.py       # conflict cases with expected actions
│   ├── test_temporal.py
│   └── test_retrieval.py
└── scripts/
    ├── run_demo.py          # ingest demo data, print decisions
    └── compare_baseline.py
```

Keep `llm.py` provider-agnostic, so swapping the API (or using a local model) touches one file.

## 8. Demo dataset design

Build this **first**. Everything else is tested against it. About 20 facts across 3 or 4 subjects, with these conflict types:

| Type | Example | Expected action |
|---|---|---|
| Plain supersession | "prod-server-1 uses Python 3.10" then "prod-server-1 moved to Python 3.12" | REPLACE (3.10 becomes historical) |
| Out-of-order arrival | Old fact arrives after the new one ("In Jan the server used 3.10") | REJECT / insert as HISTORICAL |
| Duplicate | Same fact from a second source | REJECT plus corroboration boost |
| Different context | "staging uses Python 3.11" vs production 3.12 | COEXIST |
| Refinement | "DB is Postgres" then "DB is Postgres 15.4 with pgvector" | MODIFY |
| Low-trust contradiction | Random chat message says "server is on 3.8" | DISPUTED / REJECT |
| Dependency | "billing-api pinned to py3.10 wheels" depends on server Python | Becomes STALE after the 3.12 change |
| Additive | "Team uses Slack" then "Team also uses Discord" | COEXIST |

`demo_questions.json` holds 8 to 10 questions with expected answers, such as "What Python version does prod run now?", "What did prod run in January?", "What facts might be outdated?".

## 9. UI plan (Streamlit, single page with tabs)

1. **Ingest:** a text box plus source and context selectors. After submit it shows the extracted fact and the engine's decision with its reason.
2. **Memory timeline:** for a chosen subject and attribute, a vertical timeline of values with validity ranges. Historical entries are greyed out.
3. **Graph view:** nodes are facts and edges are SUPERSEDES / CONTRADICTS / DEPENDS_ON, built with pyvis. STALE nodes are highlighted.
4. **Ask:** a question box with an optional "as of" date. It returns the answer, supporting facts, confidence and an explanation.
5. **Decision log:** a table of every decision made (action, reason, confidence).
6. **Compare (stretch):** naive memory vs MemoryMesh answers side by side.
7. **Demo button:** a one-click "Load demo scenario" that ingests the scripted dataset step by step.

## 10. One-day schedule (about 12 working hours)

| Hours | Task | Done when |
|---|---|---|
| 0:00 to 0:45 | Setup: folder, venv, requirements, `.env`, `llm.py` wrapper test | One JSON call to the LLM works |
| 0:45 to 1:45 | `demo_facts.json` and `demo_questions.json` (write these before the code) | 20 facts and 8 or more questions with expected answers |
| 1:45 to 2:45 | `store.py` with schema and CRUD | Insert, fetch and update facts and links |
| 2:45 to 4:15 | `extractor.py` and the candidate finder | Free text becomes normalized facts, and candidates are found |
| 4:15 to 6:15 | `engine.py` with decisions and guards, plus `test_engine.py` | All demo conflict types give the expected action |
| **Checkpoint at 6:15** | End-to-end CLI run: ingest, decide, store, query | Ugly but working |
| 6:15 to 7:15 | `temporal.py` and `provenance.py` | `as_of` queries and confidence work |
| 7:15 to 8:15 | `retrieval.py` with explanations | Demo questions answered correctly |
| 8:15 to 10:15 | `app.py` with timeline, graph, ask, log and demo button | Clickable demo |
| 10:15 to 11:00 | Stretch: dependency propagation and baseline comparison (skip if behind) | STALE flags and compare table |
| **Feature freeze at 11:00** | | |
| 11:00 to 12:00 | README, demo script, 2-minute recording, final submission check | Submitted |

**Rules:**
- Write the demo data before the code.
- Get a working end-to-end version by the 6:15 checkpoint, then improve it.
- No new features after the freeze.
- If behind at the checkpoint, drop the stretch goals and the decay logic first.

## 11. LLM prompts (drafts)

### Extraction prompt
```
You extract structured facts from text. Return ONLY JSON:
{"facts":[{"subject":str,"attribute":str,"value":str,"context":str|null,
"effective_date":"YYYY-MM-DD"|null,"depends_on":[str]}]}
Rules: use short snake_case attributes; keep values minimal; if the text
states a date or "since/as of/moved to", set effective_date; one fact per claim.
Text: {text}
Reference date (today): {today}
```

### Decision prompt
```
You maintain a long-term memory. Decide how a NEW fact relates to an EXISTING fact.
Actions:
- REPLACE: new fact makes existing one no longer true
- MODIFY: new fact refines/corrects existing one (give merged_value)
- COEXIST: both can be true (different context/scope or additive)
- REJECT: new fact should not enter active memory (older, duplicate, unreliable)
Consider dates, source trust and context. Return ONLY JSON:
{"action": str, "reason": str, "confidence": 0-1, "merged_value": str|null}

EXISTING: {existing_json}
NEW: {new_json}
```

Use low temperature (0 to 0.2). Validate the JSON and retry once on parse failure.

## 12. Testing and evaluation

- **Unit tests:** one test per conflict type in section 8. They should assert the final action and the resulting fact statuses.
- **Question accuracy:** run `demo_questions.json` through retrieval and report accuracy (target: 8 of 10 or better).
- **Baseline comparison:** same data and questions through the naive store, with the accuracy gap as the headline number.
- **Failure cases to handle on purpose:** malformed LLM JSON (retry, then fall back to COEXIST with a low confidence flag), unknown attribute names, facts with no date (use ingestion time).

## 13. Risks and mitigations

| Risk | Mitigation |
|---|---|
| LLM gives inconsistent decisions | Rule-based guards override it, and tests lock behavior |
| Attribute names don't match ("py version" vs "python_version") | Alias dict plus LLM-assisted normalization at extraction time |
| API rate limits or cost | Cache LLM responses by prompt hash and keep prompts short |
| UI eats too much time | Use Streamlit built-ins, keep the graph view simple, and skip styling |
| Running out of time | The 6:15 checkpoint, a strict feature freeze, and the pre-planned cut list |

## 14. Submission checklist

- [ ] README with a problem summary, architecture diagram, setup and run steps
- [ ] `requirements.txt` and `.env.example` (no real keys committed)
- [ ] Demo dataset and the "Load demo scenario" button working
- [ ] 2-minute video covering: the problem, the Python 3.10 to 3.12 example, an out-of-order fact, a stale dependency, and the baseline comparison
- [ ] Screenshots of the timeline and graph in the README
- [ ] Clear list of what was built vs future work
- [ ] Check the Official Rules page for the submission format and deadline (not shown on the track page)

## 15. Demo storyline (for the video, about 2 minutes)

1. **Problem (15s):** show a naive memory returning "Python 3.10 and 3.12" for the same server.
2. **Ingest (30s):** feed the Python 3.12 migration notice and show the REPLACE decision and its reason. 3.10 turns historical.
3. **Time travel (20s):** ask "What did prod run in January?" and then "What does it run now?"
4. **Conflicts (30s):** a duplicate from a second source (confidence rises), a low-trust contradicting message (disputed), and an out-of-order fact (inserted as history).
5. **Dependencies (15s):** the billing-api fact turns STALE with a warning.
6. **Result (10s):** the baseline comparison table. Close on the accuracy gap.
