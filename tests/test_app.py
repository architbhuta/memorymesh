"""app.py driven headless with Streamlit's AppTest: the real script, real widgets, no browser."""
import datetime as dt
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent
TIMEOUT = 60


@pytest.fixture
def at(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "none")
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=TIMEOUT)
    app.run()
    assert not app.exception, app.exception
    return app


def click(at, key):
    at.button(key=key).click().run()
    assert not at.exception, at.exception


def run_n(at, n):
    for _ in range(n):
        click(at, "next_step")


def texts(el_list):
    return " ".join(str(e.value) for e in el_list)


# -- sidebar and step-through ------------------------------------------------------

def test_fresh_app_shows_mode_progress_and_the_first_record(at):
    assert "none" in at.sidebar.markdown[0].value
    assert any("0 of 17" in e.proto.text for e in at.sidebar.get("progress"))
    assert "prod-server-1 runs Python 3.10." in texts(at.sidebar.markdown)
    assert at.session_state["now"] == dt.date(2026, 5, 15)


def test_next_step_ingests_one_record_and_shows_its_decision(at):
    click(at, "next_step")
    assert len(at.session_state["dr"].steps) == 1
    body = texts(at.markdown) + texts(at.caption) + texts(at.subheader)
    assert "r01" in body and "R2-empty-slot" in body and "matches the dataset" in body
    assert at.session_state["now"] == dt.date(2025, 11, 1)           # the clock follows the data


def test_stepping_to_the_migration_shows_a_replace_and_a_stale_warning(at):
    run_n(at, 9)
    body = texts(at.markdown)
    assert "R7-replace" in body and "Supersedes #1 Python 3.10" in body
    assert any("billing-api python_wheel_target" in str(w.value) for w in at.warning)


def test_load_all_finishes_the_demo_and_disables_the_buttons(at):
    click(at, "load_all")
    assert len(at.session_state["dr"].steps) == 17
    assert at.button(key="next_step").disabled and at.button(key="load_all").disabled
    assert at.session_state["now"] == dt.date(2026, 5, 15)


def test_reset_clears_the_memory_and_every_old_result(at):
    click(at, "load_all")
    ask_question(at, "What does prod-server-1 run?")
    fill_form(at, subject="web-1", attribute="os", value="Ubuntu 24.04")
    click(at, "ingest_structured")
    assert at.session_state["ask_result"] and at.session_state["ingest_result"]
    click(at, "reset")
    dr = at.session_state["dr"]
    assert dr.steps == [] and dr.store.all_facts() == []
    assert at.session_state["last"] is None
    assert at.session_state["ask_result"] is None and at.session_state["ingest_result"] is None
    assert at.session_state["now"] == dt.date(2026, 5, 15)


# -- decision log ------------------------------------------------------------------

def test_decision_log_lists_every_decision_with_its_rule(at):
    click(at, "load_all")
    frames = [d.value for d in at.dataframe]
    log = next(f for f in frames if "rule" in f.columns and "existing fact" in f.columns)
    assert len(log) == 17 and set(log["LLM"]) == {"no"}
    assert log.iloc[8]["rule"] == "R7-replace" and log.iloc[14]["rule"] == "R6-trust-gap"


# -- timeline ----------------------------------------------------------------------

def pick_slot(at, subject, attribute, context):
    at.selectbox(key="tl_subject").select(subject).run()
    at.selectbox(key="tl_attribute").select(attribute).run()
    at.selectbox(key="tl_context").select(context).run()
    assert not at.exception


def test_timeline_shows_each_value_with_its_state(at):
    click(at, "load_all")
    pick_slot(at, "prod-server-1", "python_version", "global")
    body = texts(at.markdown)
    for needle in ("Python 3.10", "Python 3.11", "Python 3.12", "python 3.8", "since 2026-03-01"):
        assert needle in body
    assert "🟢" in body and "⚪" in body and "🔴" in body


def test_confirm_still_valid_clears_the_stale_flag(at):
    click(at, "load_all")
    pick_slot(at, "billing-api", "python_wheel_target", "global")
    store = at.session_state["dr"].store
    assert any(f.stale_reason for f in store.all_facts())
    assert any("May be outdated" in str(w.value) for w in at.warning)
    fid = next(f.id for f in store.all_facts() if f.stale_reason)
    click(at, f"confirm_{fid}")
    assert not any(f.stale_reason for f in at.session_state["dr"].store.all_facts())
    assert not any("May be outdated" in str(w.value) for w in at.warning)


def test_timeline_of_an_empty_memory_explains_itself(at):
    assert any("empty" in str(i.value) for i in at.info)


# -- ask ---------------------------------------------------------------------------

def ask_question(at, question, **opts):
    at.text_input(key="ask_question").set_value(question)
    if "as_of" in opts:
        at.checkbox(key="ask_use_asof").check().run()        # enables the date picker on the rerun
        at.date_input(key="ask_asof").set_value(opts["as_of"])
    click(at, "ask_go")
    return at.session_state["ask_result"]


def test_ask_answers_and_explains_with_sources(at):
    click(at, "load_all")
    a = ask_question(at, "What Python version does prod-server-1 run now?")
    assert a.answer == "Python 3.12" and a.ok
    assert a.query.intent == "CURRENT"                  # the as-of picker is off unless ticked
    assert any(s.value == "Python 3.12" for s in at.success)
    body = texts(at.markdown)
    assert "migration-notice" in body and "Supersedes Python 3.10" in body
    table = next(d.value for d in at.dataframe if "sources" in d.value.columns)
    assert list(table["fact"]) == ["#9"] and table.iloc[0]["confidence"] == "0.9985"


def test_ask_with_an_as_of_date_time_travels(at):
    click(at, "load_all")
    a = ask_question(at, "What Python version does prod-server-1 run?", as_of=dt.date(2026, 1, 20))
    assert a.answer == "Python 3.11" and a.query.intent == "AS_OF"


def test_a_demo_question_can_be_picked_from_the_list(at):
    click(at, "load_all")
    q = "Is any information disputed?"
    at.selectbox(key="ask_example").select(q).run()
    assert at.text_input(key="ask_question").value == q
    click(at, "ask_go")
    assert "slack-random" in at.session_state["ask_result"].answer


def test_an_unanswerable_question_is_shown_as_a_warning_not_an_error(at):
    click(at, "load_all")
    a = ask_question(at, "Tell me something")
    assert not a.ok
    assert any("couldn't tell" in str(w.value) for w in at.warning) and not at.exception


def test_stale_warning_reaches_the_ask_tab(at):
    click(at, "load_all")
    ask_question(at, "What Python wheel target does billing-api have?")
    assert any("may be outdated" in str(w.value) for w in at.warning)


# -- ingest ------------------------------------------------------------------------

def fill_form(at, **v):
    for key, val in v.items():
        at.text_input(key=f"f_{key}").set_value(val)


def test_structured_form_ingests_a_fact_and_shows_the_card(at):
    fill_form(at, subject="web-1", attribute="py version", value="Python 3.12")
    click(at, "ingest_structured")
    fact = at.session_state["dr"].store.get_fact(1)
    assert fact.value == "Python 3.12"
    assert fact.valid_from == fact.observed_at == "2026-05-15"      # the simulated date, not the wall clock
    body = texts(at.markdown)
    assert "R2-empty-slot" in body
    assert at.session_state["dr"].store.get_fact(1).attribute == "python_version"


def test_structured_form_with_a_new_source_and_an_effective_date_and_a_dependency(at):
    click(at, "load_all")
    at.selectbox(key="src_choice").select("➕ new source…").run()
    at.text_input(key="src_new_name").set_value("pager-bot")
    at.selectbox(key="src_new_kind").select("sensor").run()
    fill_form(at, subject="prod-server-1", attribute="python_version", value="Python 3.13",
              deps="billing-api.python_wheel_target")
    at.checkbox(key="f_has_date").check().run()
    at.date_input(key="f_date").set_value(dt.date(2026, 5, 20))
    click(at, "ingest_structured")
    store = at.session_state["dr"].store
    assert store.get_source("pager-bot").trust == 0.85
    new = store.all_facts()[-1]
    assert new.value == "Python 3.13" and new.valid_from == "2026-05-20" and new.status == "ACTIVE"
    assert [d.dep_subject for d in store.dependencies_of(new.id)] == ["billing-api"]


@pytest.mark.parametrize("fields, message", [
    ({"subject": "", "attribute": "os", "value": "x"}, "subject"),
    ({"subject": "a", "attribute": "os", "value": "x", "deps": "nonsense"}, "subject.attribute"),
])
def test_structured_form_validation_errors_are_shown_not_raised(at, fields, message):
    fill_form(at, **fields)
    click(at, "ingest_structured")
    assert any(message in str(e.value) for e in at.error)
    assert at.session_state["dr"].store.all_facts() == []


def test_free_text_is_read_by_the_rule_based_reader_without_an_llm(at):
    at.text_area(key="ingest_text").set_value("prod-server-1 runs Python 3.10. Nice weather.")
    click(at, "ingest_free")
    facts = at.session_state["dr"].store.all_facts()
    assert [f.value for f in facts] == ["Python 3.10"]
    assert any("Nice weather" in str(w.value) for w in at.warning)


def test_empty_free_text_is_refused(at):
    click(at, "ingest_free")
    assert any("sentence" in str(e.value) for e in at.error)


def test_manual_facts_flow_into_the_same_memory_as_the_demo(at):
    run_n(at, 1)
    fill_form(at, subject="prod-server-1", attribute="python_version", value="Python 3.12")
    click(at, "ingest_structured")
    store = at.session_state["dr"].store
    assert [f.status for f in store.slot_facts("prod-server-1", "python_version", "global")] == ["HISTORICAL", "ACTIVE"]


# -- graph and compare -------------------------------------------------------------

def test_graph_tab_renders_the_dot_for_the_current_memory(at):
    click(at, "load_all")
    charts = at.get("graphviz_chart")
    assert len(charts) == 1
    dot = charts[0].proto.spec
    assert "SUPERSEDES" in dot and "DEPENDS_ON" in dot and dot.count(" -> ") == 7


def test_compare_tab_shows_both_scores_and_does_not_depend_on_the_live_memory(at):
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["MemoryMesh"] == "12/12" and metrics["Naive baseline"].endswith("/12")
    assert int(metrics["Naive baseline"].split("/")[0]) < 12


def test_compare_table_leads_with_the_verdicts_so_they_stay_visible(at):
    table = next(d.value for d in at.dataframe if "Baseline answer" in d.value.columns)
    assert list(table.columns)[:3] == ["id", "MemoryMesh", "Baseline"]
    assert list(table["MemoryMesh"]) == ["✓"] * 12 and "✗" in set(table["Baseline"])
    assert len(table) == 12


def test_compare_k_slider_changes_the_baseline_run(at):
    at.slider(key="cmp_k").set_value(2).run()                 # baseline: 1/12 at k=2, 2/12 at k=3
    assert not at.exception
    assert {m.label: m.value for m in at.metric} == {"MemoryMesh": "12/12", "Naive baseline": "1/12"}


def test_graph_subject_filter_limits_the_nodes(at):
    click(at, "load_all")
    at.selectbox(key="graph_subject").select("team").run()
    dot = at.get("graphviz_chart")[0].proto.spec
    assert dot.count("fillcolor") == 2 and "team chat_tools" in dot and "prod-server-1" not in dot


# -- really launching it -----------------------------------------------------------

def test_the_server_starts_and_serves_the_app(tmp_path):
    port = 8765 + (int(time.time()) % 200)
    p = subprocess.Popen([sys.executable, "-m", "streamlit", "run", "app.py", "--server.headless", "true",
                          "--server.port", str(port), "--browser.gatherUsageStats", "false"],
                         cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        for _ in range(60):
            try:
                with urllib.request.urlopen(f"http://localhost:{port}/_stcore/health", timeout=1) as r:
                    assert r.read() == b"ok"
                    break
            except OSError:
                if p.poll() is not None:
                    pytest.fail(f"streamlit exited early: {p.stdout.read()}")
                time.sleep(0.5)
        else:
            pytest.fail("streamlit did not become healthy")
        with urllib.request.urlopen(f"http://localhost:{port}/", timeout=5) as r:
            assert r.status == 200 and b"streamlit" in r.read().lower()
    finally:
        p.terminate()
        p.wait(timeout=10)
