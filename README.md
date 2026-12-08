# MemoryMesh: conflict-aware long-term memory for AI

SpectoV National Hackathon (SNH'26), AI track, challenge SNH-AI-03. Individual entry.

MemoryMesh is a memory layer that decides what to do with each new piece of information: replace an old memory, refine it, keep both, or reject the newcomer. It records when each fact was true, where it came from, how far to trust it, and what depends on it. The default mode needs no API key and makes no model calls.

| | |
|---|---|
| Tests | 648 pass, 1 skipped (a Graphviz `dot` check; the binary is not installed here) |
| Demo check | 17 decisions, 13 facts, 6 links match the dataset's expected values |
| Baseline comparison | MemoryMesh 12/12, naive keyword memory 2/12 (top-3 retrieval) |
| LLM calls in the demo | 0 |

## 1. The problem

A standard AI memory (a vector store plus similarity search) stores facts and fetches them by similarity. It does not know that "prod-server-1 runs Python 3.10" stopped being true when "prod-server-1 moved to Python 3.12" arrived, so it returns both, or the wrong one. It also cannot tell a trusted runbook from a throwaway chat message, cannot answer "what did prod run in January?", and cannot warn that a fact built on the old value may now be wrong.

## 2. What it does

- **Replace, modify, coexist, reject.** Every new fact is compared with what is already stored in the same slot, a `(subject, attribute, context)` triple. Facts are never deleted: replacing closes the old fact's interval and marks it HISTORICAL.
- **Valid-time timeline.** Each fact holds for a half-open interval `[valid_from, valid_to)`. A fact that arrives late but describes the past is inserted into the gap in the timeline. Questions can ask about now, a day, a month, a year, or the full history.
- **Provenance with noisy-OR confidence.** A fact can have many sources, each with a trust score. Confidence is `1 - product(1 - trust_i)` over distinct sources, so a second independent source always raises it and it never passes 1. The same source repeating itself does not count. In the demo, Python 3.12 goes 0.9 (migration-notice), 0.99 (+ ops-runbook), 0.9985 (+ monitoring-agent).
- **Trust-gated disputes.** A single weak source cannot overturn a trusted fact. If its trust is more than 0.3 below the active fact's confidence, it is stored as DISPUTED with a CONTRADICTS link, and the active fact is unchanged. Independent corroboration can later promote it.
- **Dependency staleness.** A fact can declare what it depends on (by slot, not by fact id). When that slot's value is replaced, dependents get a stale flag that says what changed and when. They stay ACTIVE; the flag is a warning, and a "Confirm still valid" button clears it.
- **Explained answers.** Every answer comes with its sources and trust, validity interval, what it superseded, and any dispute or stale warning. Answers are produced from templates, so no model is needed to phrase them.

## 3. Architecture

Design principle: **deterministic where it can be, model where it must be.** Dates, trust, duplicates and ordering are decided by rules. A model is consulted only to judge the meaning of two different values in a single-valued slot (and to resolve ambiguous attribute names), and the rules then validate or override its output. Every decision stores the rule that fired and whether a model was used.

```
 text or form
      |
      v
 extractor.py       free text or a structured form -> Claim
      |             (the scripted demo is pre-structured and skips this step)
      v
 normalize.py       subject / attribute aliases, value normalization, cardinality
      |
      v
 engine.py          slot lookup, then rules R1..R7 in order
      |               R1-R3 end the decision; R4 classifies the relation;
      |               R5-R7 place the fact
      |               gray zone only -> llm.py relation check (validated by the rules)
      |
      +--> temporal.py    interval math, gap insertion
      +--> provenance.py  sources, noisy-OR confidence, corroboration
      +--> deps.py        dependency capture, stale flags
      v
 store.py           SQLite: facts, sources, fact_sources, links, dependencies, decisions
      |
      v
 query.py           question -> {intent, subject, attribute, context, date | range}
      |
      v
 retrieval.py       deterministic lookup + templated answer with explanation
      |
      v
 app.py             Streamlit UI (ui_model.py, graph.py)      baseline/  naive memory
                                                              compared on the same questions
```

| File | Responsibility |
|---|---|
| `app.py` | Streamlit UI: sidebar step-through, tabs for Ingest, Timeline, Ask, Graph, Decision log, Compare. Layout only. |
| `memorymesh/engine.py` | Slot lookup and decision rules R1 to R7. One transaction and one `decisions` row per ingest. |
| `memorymesh/temporal.py` | Half-open intervals, `as_of`, `during`, timeline, gap insertion. Never reads the wall clock. |
| `memorymesh/provenance.py` | Noisy-OR confidence, source listing, corroboration counts. |
| `memorymesh/deps.py` | Dependency capture by slot key, stale propagation, "confirm still valid". |
| `memorymesh/query.py` | Question parser: intents CURRENT, AS_OF, HISTORY, STALE, DISPUTED, SOURCES. Keyword rules, or an LLM with the rules as fallback. |
| `memorymesh/retrieval.py` | Lookups by intent and templated answers with explanations. Read-only. |
| `memorymesh/extractor.py` | Structured form, rule-based sentence reader, optional LLM extraction. |
| `memorymesh/normalize.py` | Deterministic subject, attribute and value normalization. |
| `memorymesh/store.py` | SQLite schema and CRUD. No decision logic. |
| `memorymesh/llm.py` | One `call_json` interface. Providers: `none` (default), `replay`, `openai_compat`. |
| `memorymesh/config.py` | Trust defaults, thresholds, the attribute registry. |
| `memorymesh/scoring.py` | The question scorer shared by MemoryMesh and the baseline. |
| `memorymesh/graph.py`, `ui_model.py` | Graphviz DOT output and the data the UI shows, kept pure so they are testable without a browser. |
| `memorymesh/demo.py` | Ingests the scripted dataset and checks it against its expectations. |
| `baseline/naive_memory.py`, `baseline/compare.py` | The comparison system and the side-by-side runner. It imports nothing from `memorymesh`; a test enforces that. |
| `scripts/run_demo.py`, `scripts/compare_baseline.py` | Command-line demo and comparison, each with a `--check` mode. |
| `data/demo_facts.json`, `data/demo_questions.json` | 17 scripted records (6 sources, 3 subjects) with expected decisions, and 12 questions with expected and forbidden values. |

The simulated clock is used throughout: every engine call takes `now`, and no code reads the wall clock, so runs are deterministic.

## 4. Decision rules

R1 to R3 end the decision as soon as one matches. R4 only classifies the relation between the new value and the fact covering its date. R5 to R7 then place the fact, and the first that matches wins. The rule label is stored with each decision.

| Rule | Label | Condition | Result |
|---|---|---|---|
| R1 | `R1-duplicate` | The slot already has a fact with the same normalized value, and the new fact's date falls inside its interval (or that fact is ACTIVE). | **REJECT** as a duplicate. The new source is attached to the existing fact and confidence is recomputed (a repeat from the same source changes nothing). If the existing fact was DISPUTED, the R6 check is run again; once its confidence is no longer below the active fact's confidence minus 0.3, it is promoted. |
| R2 | `R2-empty-slot` / `R2-other-context` | The slot has no undisputed fact. | **ADD**. If the same subject and attribute exist in another context, **COEXIST** (both are true). |
| R3 | `R3-multi-valued` | The attribute holds several values (for example chat tools). | **COEXIST**: insert as ACTIVE. |
| R4 | `R4-superset` / `R4-llm` | Single-valued slot, different value. | If the new value's tokens are a strict superset of the old: **MODIFY** (a refinement, such as "Postgres" to "Postgres 15.4 with pgvector"). Otherwise, if an LLM is available it picks REPLACE, MODIFY or COEXIST. With no LLM: REPLACE. An invalid LLM answer falls back to REPLACE. |
| R5 | `R5-out-of-order` | The new fact is dated before a fact already on the timeline. | **COEXIST (temporal)**: insert as HISTORICAL into the gap (`valid_to` = the next fact's start), truncate the predecessor's interval, add a PRECEDES link. The ACTIVE fact never changes. |
| R6 | `R6-trust-gap` | The R4 result would close the ACTIVE fact (or, for an LLM COEXIST, sit beside it), and the new source's trust is below the active fact's confidence minus 0.3. | **REJECT** from active memory: store as DISPUTED and add a CONTRADICTS link. The ACTIVE fact is unchanged. A gap of exactly 0.3 is not disputed. |
| R7 | `R7-replace` | Otherwise. | **REPLACE**: close the old fact at the new fact's start (HISTORICAL), insert the new one as ACTIVE, add SUPERSEDES, and flag dependents as stale. **MODIFY** does the same with a REFINES link and no stale propagation. |

Two behaviours changed during review, and this table reflects them:

- **R1 promotion.** A DISPUTED fact is promoted once it passes the R6 re-check, so corroboration can never weaken a claim: a source that would replace the active fact on its own still does so after a weak source said the same thing first.
- **R6 before an LLM COEXIST.** In a single-valued slot, R6 also applies when an LLM judges COEXIST, so a model cannot slip a low-trust fact in beside a trusted one.

Rules for LLM output: the action must be REPLACE, MODIFY or COEXIST; R5 and R6 always run after it, so a model can neither overwrite newer facts with older ones nor override a trust gap. On an error the rule default is used and the decision is logged as `llm-fallback`.

All seven rules fire in the scripted demo (a test asserts this): R1 on r11, r12, r14, r16; R2 on r01 to r06; R3 on r07; R4 on r08; R5 on r13; R6 on r15; R7 on r09, r10, r17.

## 5. Demo walkthrough

The sidebar's **Next step** button ingests one scripted record and shows its decision; **Load all** ingests the rest; **Reset DB** starts over. The simulated date ("today" for the demo) is 2026-05-15. Screenshots are in [docs/screenshots/](docs/screenshots/).

**1. Fresh start.** No LLM is configured (`LLM mode: none`), and 0 of 17 records are ingested. The next record is shown in the sidebar.

![Fresh start](docs/screenshots/01-fresh.png)

**2. REPLACE and a stale flag.** Record r09 ("prod-server-1 was migrated to Python 3.12 today") fires `R7-replace`. Python 3.10 becomes HISTORICAL, and billing-api's wheel target, which was built for 3.10, is flagged stale with the reason "Depends on prod-server-1.python_version (global), which changed from 3.10 to 3.12 on 2026-03-01".

![REPLACE and stale flag](docs/screenshots/02-replace-and-stale.png)

**3. Out-of-order insert into the timeline.** Record r13 is learned on 2026-04-10 but says Python 3.11 was a trial from 2026-01-15. `R5-out-of-order` inserts it as HISTORICAL between 3.10 and 3.12 and truncates 3.10 to end on 2026-01-15; the active fact is untouched. The same timeline shows the disputed "python 3.8" from slack-random (red, trust 0.4, contradicting the active 3.12) and each fact's confidence and sources.

![Timeline](docs/screenshots/03-timeline.png)

**4. Ask, with explanations.** "What Python version did prod-server-1 run in January 2026?" returns both 3.10 and 3.11, because both were true during part of the month. The "Why" panel gives each value's interval, sources and lineage, and the table lists the supporting facts.

![Ask](docs/screenshots/04-ask.png)

**5. Graph.** Facts coloured by status (green active, grey historical, red disputed, amber outline stale) with SUPERSEDES, REFINES, PRECEDES and CONTRADICTS edges, and a dashed DEPENDS_ON edge from the stale fact to the fact that now holds the value it depends on.

![Graph](docs/screenshots/05-graph.png)

**6. Decision log.** Every decision with its rule and reason. The header reads "17 decisions, 0 used the LLM".

![Decision log](docs/screenshots/06-decision-log.png)

**7. Compare.** MemoryMesh and the naive baseline answer the same 12 questions, graded by the same scorer: 12/12 against 2/12. The slider changes the number of sentences the baseline retrieves (k), and an expander shows its accuracy at other values of k.

![Compare](docs/screenshots/07-compare.png)

## 6. Setup and run

No API key is needed. Developed and tested on Python 3.13 (Streamlit 1.68, httpx 0.29).

```bash
git clone https://github.com/architbhuta/memorymesh.git
cd memorymesh
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt     # streamlit, httpx, python-dotenv, pytest
cp .env.example .env                # optional; the default is LLM_PROVIDER=none
streamlit run app.py
```

Then open the URL Streamlit prints and click **Next step** in the sidebar.

Checks, from the repository root:

```bash
python scripts/run_demo.py --check --quiet     # CHECK PASSED: 17 decisions, 13 facts, 6 links match the spec.
python scripts/compare_baseline.py --check     # CHECK PASSED: MemoryMesh 12/12 beats the baseline 2/12.
python -m pytest                               # 648 passed, 1 skipped
```

`python scripts/run_demo.py` without `--quiet` prints every decision with its rule and reason. `python scripts/compare_baseline.py --full --sweep` prints untruncated answers and the baseline at k = 1 to 5.

**Optional LLM provider.** `openai_compat` sends requests to any OpenAI-compatible `/chat/completions` endpoint (the `.env.example` lists Google Gemini, Groq and local Ollama as examples). Set `LLM_PROVIDER`, `LLM_BASE_URL`, `LLM_API_KEY` and `LLM_MODEL` in `.env`. It is not used by the demo, the tests or any number in this README. The `replay` provider serves recorded responses from `data/llm_cache.json`, but no cache file is committed, so it has nothing to replay in a fresh clone.

The UI keeps its data in an in-memory SQLite database that belongs to the browser session, so nothing is written to disk and each new session starts empty.

## 7. Evaluation

Both systems ingest the same 17 records in the same order and answer the same 12 questions. One scorer grades both: an answer is correct if it contains every expected value and none of the forbidden ones, matched on token boundaries (so "3.1" never matches "3.10"). MemoryMesh is scored on its short answer, the baseline on its retrieved sentences joined together.

| System | Correct | Method |
|---|---|---|
| MemoryMesh | 12/12 | rules engine, timeline, provenance, dependency flags |
| Naive baseline | 2/12 | append-only list of raw sentences; top-3 by keyword overlap |

The baseline passes only q08 (billing-api's database) and q10 (chat tools). Both expect several values, and at k = 3 its retrieved sentences happened to contain them without any forbidden value. It fails every question that depends on what is current, what was true on a date, or where a fact came from.

**The baseline's weakness is not a tuning choice.** At k = 1 to 17 with the default tie-break (ties in keyword overlap go to the newest sentence, the generous choice for a memory that cannot tell old from new), it never scores above 2/12. With the opposite tie-break (oldest first) it peaks at 3/12, at k = 6. Even picking the best k and the best tie-break separately for every question, it solves only 6/12 (q01, q02, q04, q06, q07 and q11 are never solved). Tests in [tests/test_compare_baseline.py](tests/test_compare_baseline.py) run both sweeps and assert the baseline stays at or below 4/12 at every k; the exact figures above (and the 6/12 per-question best) come from a one-off script run against the frozen code, which is not committed. The CLI's `--sweep` flag covers k = 1 to 5 with the default tie-break only.

**Caveats, stated plainly:**

- The 12 questions are in-sample. They were written together with the dataset, and the rule-based question parser was built to handle them. 12/12 shows the system handles the scenarios it was designed for, not that it generalizes to arbitrary questions.
- The baseline has no LLM reader. This compares what each memory returns, not end-to-end question answering. A model reading the baseline's retrieved sentences might do better than the raw output is scored here, although for q01 those sentences contain 3.8, 3.10 and 3.12 with nothing marking which is current.
- q06 ("Which facts might be outdated?") and q07 ("Is any information disputed?") need capabilities the baseline does not have by design: staleness tracking and dispute tracking. They are a feature gap rather than a retrieval-quality difference.
- The dataset is small (17 records, 3 subjects) and hand-built.

## 8. Testing

648 tests pass and 1 is skipped. The skipped test pipes the graph output through the Graphviz `dot` binary and runs only where it is installed; the app itself does not call `dot`. All tests run offline in `LLM_PROVIDER=none` mode, or against a scripted fake LLM.

| Area | Tests |
|---|---|
| Engine rules | One or more tests per rule R1 to R7 (action, rule label, and the status and interval of every affected fact), plus boundary cases (a trust gap of exactly 0.3, just below it), DISPUTED promotion, LLM fallbacks and "the LLM cannot override R5 or R6", and atomicity. [tests/test_engine.py](tests/test_engine.py) |
| Golden demo | The full dataset is ingested and every decision and final fact state is compared with the dataset's expectations; every rule fires; no LLM is used; MemoryMesh scores 12/12. [tests/test_demo_golden.py](tests/test_demo_golden.py), [tests/test_demo.py](tests/test_demo.py), [tests/test_dataset.py](tests/test_dataset.py) |
| Temporal | Half-open intervals, `as_of`, `during`, gap insertion. |
| Provenance | Noisy-OR, repeated sources, corroboration. |
| Dependencies | Capture by slot key, stale propagation, confirm and clear. |
| Parser and retrieval | Intents, subjects, attributes, date and range parsing, refusal of open-ended dates, explained answers for every intent. |
| Extractor and LLM wrapper | Structured form, rule-based reader, degradation when the model fails or is unavailable. |
| Baseline and scoring | Baseline behaviour, the shared scorer, the comparison table and CLI, the k sweeps. |
| UI | `ui_model.py`, `graph.py` and the Streamlit app, using plain data and Streamlit's test harness. |

The engine rules were also mutation-tested: during review the rule logic was deliberately broken to check that a test fails, and the gaps this found were closed with new tests (for example the R7 close date, an R6 gap just below the line, and which duplicate R1 prefers). The mutation runs themselves are not part of the repository, so they cannot be reproduced from a clone.

## 9. Technologies used

| Technology | Use |
|---|---|
| Python 3.13 | Everything. |
| SQLite (standard library `sqlite3`) | Storage for facts, sources, links, dependencies and the decision log. |
| `difflib` (standard library) | Fuzzy attribute-name matching. |
| Streamlit | The UI. |
| Graphviz, via `st.graphviz_chart` | The memory graph, drawn from a DOT string. |
| httpx | HTTP client for the optional OpenAI-compatible LLM provider only. |
| python-dotenv | Loads `.env`. |
| pytest | Test suite. |

No models, pretrained weights, embeddings, external datasets or external APIs are used in the default mode. The optional LLM provider speaks the OpenAI-compatible chat API and is not used by the demo, the tests or the reported results. The demo dataset is original, written for this project.

## 10. Built and future work

**Built.** Everything in the design spec ([PLAN.md](PLAN.md)): the contradiction engine with rules R1 to R7, valid-time reasoning with out-of-order insertion, provenance with noisy-OR confidence, trust-gated disputes with promotion, dependency staleness with a confirm button, a question parser and explained answers for six intents, the Streamlit UI with step-through, graph, decision log and comparison tab, the naive baseline and comparison scripts, the optional LLM provider, and the test suite.

**Known limitations.** These are real and unfixed:

- **R5 has no trust check.** A weak source dated on the same day as a trusted historical fact can replace it in history: the weak fact takes the interval and the trusted fact's interval collapses to nothing, so it no longer answers any date. (Reproduced with a 0.4-trust chat source against a 0.9-trust document.)
- **Open-ended dates are refused, not answered.** "Before", "after", "since", "until" and "between" with a date produce a parse problem. Only a single day, a month or a year is supported.
- **An LLM COEXIST in a single-valued slot can leave two ACTIVE facts** after a later REPLACE, because the replacement closes only the fact covering its date. This needs an LLM to trigger; the rules-only mode never produces it.
- **With an LLM, out-of-order inserts still consult it** and are logged with `used_llm` set, even though R5 decides the outcome.
- **A promoted dispute keeps the weak source's original start date**, not the date the corroboration arrived.

**Future work.**

- Retraction ("we no longer use Slack"), which needs a way to end a fact without a replacement.
- Confidence decay over time.
- Bitemporal queries ("what did we believe on date X"). `observed_at` is already stored, so this stays possible.
- Embeddings for matching attribute names and values that the alias registry and `difflib` miss.
- Postgres as the scaling path. SQLite is the only supported store, and slots are indexed so lookups stay cheap.
