"""MemoryMesh: a Streamlit front end for the memory engine (PLAN.md §9).

    streamlit run app.py

Sidebar: LLM mode, simulated date, Reset, and the demo step-through ("Next step" ingests one
scripted record and shows its decision). Tabs: Ingest, Timeline, Ask, Graph, Decision log, Compare.
All logic lives in memorymesh/ (ui_model.py holds what is shown); this file only lays it out.
"""
from __future__ import annotations

from datetime import date

import pandas as pd
import streamlit as st

from baseline import compare
from memorymesh import config, demo, deps, ui_model
from memorymesh.extractor import ExtractionError, from_structured
from memorymesh.graph import to_dot
from memorymesh.llm import get_llm
from memorymesh.retrieval import ask

st.set_page_config(page_title="MemoryMesh", page_icon="🧠", layout="wide")

STATE_ICON = {"active": "🟢", "historical": "⚪", "disputed": "🔴"}
STATE_COLOR = {"active": "green", "historical": "gray", "disputed": "red"}
KINDS = list(config.TRUST_DEFAULTS)
NEW_SOURCE = "➕ new source…"


# -- state -------------------------------------------------------------------------

def _llm():
    if "llm" not in st.session_state:
        st.session_state.llm = get_llm()
    return st.session_state.llm


def _default_now() -> date:
    return date.fromisoformat(demo.load()["_meta"]["now"])


def _fresh() -> None:
    s = st.session_state
    s.dr = demo.start(llm=_llm())
    s.last = None
    s.ask_result = None
    s.ingest_result = None
    s.now = _default_now()


def _show_step(res) -> None:
    rec, out = res
    s = st.session_state
    s.last = {"rec": rec, "card": ui_model.outcome_card(s.dr.store, out),
              "matched": ui_model.matches_expected(rec, out)}
    s.now = date.fromisoformat(rec["observed_at"])      # the simulated clock follows the data


def _next_step() -> None:
    res = st.session_state.dr.step()
    if res:
        _show_step(res)


def _load_all() -> None:
    res = None
    while (step := st.session_state.dr.step()) is not None:
        res = step
    if res:
        _show_step(res)
    st.session_state.now = _default_now()


def _pick_example() -> None:
    choice = st.session_state.ask_example
    if choice != "—":
        st.session_state.ask_question = choice


if "dr" not in st.session_state:
    _fresh()
dr = st.session_state.dr
store = dr.store
llm = _llm()
now = st.session_state.now.isoformat()


# -- shared widgets ----------------------------------------------------------------

def render_card(card: ui_model.Card) -> None:
    c1, c2 = st.columns([1, 5])
    with c1:
        st.badge(card.action, color=card.color)
    with c2:
        st.markdown(f"**{card.rule}**" + (f" → new fact is **{card.status}**" if card.status else "")
                    + ("  · used LLM" if card.used_llm else ""))
    st.write(card.reason)
    for line in card.affected:
        st.markdown(f"- {line}")
    for line in card.stale:
        st.warning(f"⚠ now stale: {line}")


def source_picker() -> tuple[str, str]:
    names = [s.name for s in store.list_sources()]
    choice = st.selectbox("Source", [*names, NEW_SOURCE], key="src_choice")
    if choice == NEW_SOURCE:
        c1, c2 = st.columns(2)
        name = c1.text_input("New source name", key="src_new_name").strip()
        kind = c2.selectbox("Kind (sets its default trust)", KINDS, key="src_new_kind",
                            format_func=lambda k: f"{k} ({config.TRUST_DEFAULTS[k]})")
        return name, kind
    return choice, store.get_source(choice).kind


# -- sidebar -----------------------------------------------------------------------

with st.sidebar:
    st.title("🧠 MemoryMesh")
    st.markdown(f"**LLM mode:** `{llm.mode}`" + ("" if llm.available else " — rules only"))
    st.date_input("Simulated date (“today”)", key="now", min_value=date(2000, 1, 1),
                  max_value=date(2100, 1, 1))
    st.divider()
    st.subheader("Demo step-through")
    done, total, nxt = ui_model.step_progress(dr)
    st.progress(done / total if total else 0.0, text=f"{done} of {total} records ingested")
    if nxt:
        st.caption(f"Next: {nxt['id']} ({nxt['observed_at']}, {nxt['source']})")
        st.write(f"“{nxt['raw_text']}”")
    else:
        st.caption("All scripted records ingested.")
    c1, c2 = st.columns(2)
    c1.button("Next step", key="next_step", on_click=_next_step, disabled=nxt is None, type="primary")
    c2.button("Load all", key="load_all", on_click=_load_all, disabled=nxt is None)
    st.button("Reset DB", key="reset", on_click=_fresh)


def _table_height(n_rows: int) -> int:
    """Tall enough to show every row (36px per row plus the header), capped for very long logs."""
    return min(36 * (n_rows + 1) + 4, 900)


# -- tabs --------------------------------------------------------------------------

t_ingest, t_timeline, t_ask, t_graph, t_log, t_compare = st.tabs(
    ["Ingest", "Timeline", "Ask", "Graph", "Decision log", "Compare"])

# Ingest ---------------------------------------------------------------------------
with t_ingest:
    last = st.session_state.last
    if last:
        rec = last["rec"]
        st.subheader(f"Last scripted step: {rec['id']}")
        st.caption(f"{rec['observed_at']} · {rec['source']}")
        st.markdown(f"> {rec['raw_text']}")
        render_card(last["card"])
        st.caption("✅ matches the dataset's expected decision" if last["matched"]
                   else "❌ differs from the dataset's expected decision")
        st.divider()

    st.subheader("Add a fact")
    st.caption(f"Decisions use the simulated date **{now}**. "
               + ("Free text is read by the LLM." if llm.available else
                  "No LLM is configured: free text uses a rule-based reader for simple sentences."))
    source, kind = source_picker()

    st.markdown("**Free text**")
    text = st.text_area("A sentence or two", key="ingest_text",
                        placeholder="prod-server-1 was migrated to Python 3.12 today.")
    if st.button("Extract and ingest", key="ingest_free"):
        if not source:
            st.error("Give the new source a name.")
        elif not text.strip():
            st.error("Write a sentence first.")
        else:
            st.session_state.ingest_result = ui_model.ingest_text(
                dr.engine, text, source, kind=kind, now=now)

    st.markdown("**Structured form**")
    f1, f2, f3 = st.columns(3)
    subject = f1.text_input("Subject", key="f_subject", placeholder="prod-server-1")
    attribute = f2.text_input("Attribute", key="f_attribute", placeholder="python_version")
    value = f3.text_input("Value", key="f_value", placeholder="Python 3.12")
    g1, g2, g3 = st.columns(3)
    context = g1.text_input("Context (optional)", key="f_context", placeholder="production")
    has_date = g2.checkbox("States an effective date", key="f_has_date")
    eff = g2.date_input("Effective date", key="f_date", value=st.session_state.now,
                        disabled=not has_date)
    deps_text = g3.text_input("Depends on (optional)", key="f_deps",
                              placeholder="prod-server-1.python_version")
    if st.button("Ingest fact", key="ingest_structured"):
        try:
            if not source:
                raise ExtractionError("source is required (name the new source)")
            claim = from_structured(subject, attribute, value, source, context=context,
                                    date=eff.isoformat() if has_date else None,
                                    raw_text=f"{subject} {attribute}: {value}",
                                    depends_on=ui_model.parse_dependencies(deps_text))
            st.session_state.ingest_result = ui_model.IngestResult(
                None, (ui_model.ingest_claim(dr.engine, claim, kind=kind, now=now),))
        except (ExtractionError, ValueError) as e:
            st.session_state.ingest_result = None
            st.error(str(e))

    res = st.session_state.ingest_result
    if res:
        st.subheader("Result")
        ext = res.extraction
        if ext and ext.fallback_reason:
            st.info(f"Used the rule-based reader: {ext.fallback_reason}")
        for o in res.outcomes:
            render_card(ui_model.outcome_card(store, o))
            st.divider()
        if ext:
            for sentence in ext.skipped:
                st.warning(f"Could not read a fact from: “{sentence}”")

# Timeline -------------------------------------------------------------------------
with t_timeline:
    options = ui_model.slot_options(store)
    if not options:
        st.info("The memory is empty. Press **Next step** in the sidebar, or add a fact.")
    else:
        c1, c2, c3 = st.columns(3)
        subj = c1.selectbox("Subject", list(options), key="tl_subject")
        attr = c2.selectbox("Attribute", list(options[subj]), key="tl_attribute")
        ctx = c3.selectbox("Context", options[subj][attr], key="tl_context")
        for e in ui_model.timeline_entries(store, subj, attr, ctx):
            color = STATE_COLOR[e.state]
            with st.container(border=True):
                head, meta = st.columns([3, 2])
                with head:
                    st.markdown(f"{STATE_ICON[e.state]} :{color}[**{e.value}**]  \n"
                                f":{color}[{e.interval}]")
                    for n in e.notes:
                        st.caption(n)
                with meta:
                    st.badge(e.status, color=color)
                    st.caption(f"confidence {e.confidence:.4g} · " +
                               ", ".join(f"{name} ({trust:.4g})" for name, trust in e.sources))
                if e.stale_reason:
                    st.warning(f"⚠ May be outdated: {e.stale_reason}")
                    if st.button("Confirm still valid", key=f"confirm_{e.fact_id}"):
                        deps.confirm_still_valid(store, e.fact_id, now)
                        st.rerun()

# Ask ------------------------------------------------------------------------------
with t_ask:
    examples = ["—", *[q["question"] for q in compare.load_questions()["questions"]]]
    st.selectbox("Try a demo question", examples, key="ask_example", on_change=_pick_example)
    question = st.text_input("Question", key="ask_question",
                             placeholder="What Python version does prod-server-1 run now?")
    d1, d2 = st.columns([1, 2])
    use_asof = d1.checkbox("Answer as of a date", key="ask_use_asof")
    asof = d2.date_input("As of", key="ask_asof", value=st.session_state.now, disabled=not use_asof)
    if st.button("Ask", key="ask_go", type="primary"):
        st.session_state.ask_result = ask(store, question, now=now, llm=llm,
                                          as_of=asof.isoformat() if use_asof else None)
    a = st.session_state.ask_result
    if a:
        (st.success if a.ok else st.warning)(a.answer)
        for w in a.warnings:
            st.warning(f"⚠ {w}")
        if a.explanation:
            st.markdown("**Why**")
            st.markdown(a.explanation.replace("\n", "  \n"))
        rows = ui_model.supporting_facts(store, a)
        if rows:
            st.markdown("**Supporting facts**")
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        with st.expander("How the question was read"):
            st.json(ui_model.parse_summary(a.query))

# Graph ----------------------------------------------------------------------------
with t_graph:
    subjects = store.subjects()
    if not subjects:
        st.info("The memory is empty.")
    else:
        pick = st.selectbox("Subject", ["All", *subjects], key="graph_subject")
        st.graphviz_chart(to_dot(store, subject=None if pick == "All" else pick),
                          width="stretch")
        st.caption("Green active · grey historical · red disputed · amber outline stale. "
                   "Arrows point from the newer fact to what it acted on; dashed orange is DEPENDS_ON.")

# Decision log ---------------------------------------------------------------------
with t_log:
    rows = ui_model.decision_rows(store)
    if not rows:
        st.info("No decisions yet.")
    else:
        used = sum(r["LLM"] == "yes" for r in rows)
        st.caption(f"{len(rows)} decisions, {used} used the LLM. Every decision names the rule that fired.")
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", height=_table_height(len(rows)),
                     column_config={"#": st.column_config.NumberColumn(width="small"),
                                    "when": st.column_config.TextColumn(width="small"),
                                    "reason": st.column_config.TextColumn(width="large")})


# Compare --------------------------------------------------------------------------
@st.cache_data
def _comparison(k: int):
    return compare.run_comparison(k)


@st.cache_data
def _sweep():
    return compare.sweep(range(1, 6))


with t_compare:
    st.caption("Both systems ingest the same 17 scripted records in the same order and answer the same "
               "12 questions, graded by the same scorer. This runs the demo from scratch, independent "
               "of the memory above.")
    k = st.slider("Sentences the baseline retrieves (k)", 1, 8, 3, key="cmp_k")
    c = _comparison(k)
    m1, m2 = st.columns(2)
    m1.metric("MemoryMesh", f"{c.memorymesh_correct}/{c.total}")
    m2.metric("Naive baseline", f"{c.baseline_correct}/{c.total}")
    mark = lambda ok: "✓" if ok else "✗"
    st.dataframe(pd.DataFrame([{"id": r.id, "MemoryMesh": mark(r.memorymesh_correct),
                                "Baseline": mark(r.baseline_correct), "question": r.question,
                                "MemoryMesh answer": r.memorymesh, "Baseline answer": r.baseline}
                               for r in c.rows]), hide_index=True, width="stretch",
                 height=_table_height(len(c.rows)),
                 column_config={"id": st.column_config.TextColumn(width="small"),
                                "MemoryMesh": st.column_config.TextColumn(width="medium"),
                                "Baseline": st.column_config.TextColumn(width="medium"),
                                "question": st.column_config.TextColumn(width="large"),
                                "MemoryMesh answer": st.column_config.TextColumn(width="large"),
                                "Baseline answer": st.column_config.TextColumn(width="large")})
    with st.expander("Baseline accuracy by k (it does not depend on tuning k)"):
        sweep = _sweep()
        st.table(pd.DataFrame({"k": list(sweep), "baseline correct": list(sweep.values())}))
