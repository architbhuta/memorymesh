"""Pure view-model helpers behind app.py: everything the UI shows, testable without a browser."""
import pytest

from memorymesh import demo, ui_model
from memorymesh.engine import Claim
from memorymesh.store import Store


@pytest.fixture(scope="module")
def dr():
    return demo.run()


# -- slot choices ------------------------------------------------------------------

def test_slot_options_group_subject_attribute_context(dr):
    opts = ui_model.slot_options(dr.store)
    assert list(opts) == ["billing-api", "prod-server-1", "team"]
    assert opts["billing-api"]["database"] == ["production", "staging"]
    assert opts["prod-server-1"]["python_version"] == ["global"]
    assert ui_model.slot_options(Store()) == {}


# -- timeline ----------------------------------------------------------------------

def test_timeline_orders_by_validity_and_classifies_each_state(dr):
    t = ui_model.timeline_entries(dr.store, "prod-server-1", "python_version", "global")
    assert [(e.value, e.state) for e in t] == [
        ("Python 3.10", "historical"), ("Python 3.11", "historical"),
        ("Python 3.12", "active"), ("python 3.8", "disputed")]
    assert [e.interval for e in t] == ["2025-11-01 to 2026-01-15", "2026-01-15 to 2026-03-01",
                                       "since 2026-03-01", "since 2026-04-20"]


def test_timeline_entry_carries_sources_confidence_and_lineage(dr):
    t = {e.value: e for e in ui_model.timeline_entries(dr.store, "prod-server-1", "python_version", "global")}
    e = t["Python 3.12"]
    assert e.sources == (("migration-notice", 0.9), ("ops-runbook", 0.9), ("monitoring-agent", 0.85))
    assert e.confidence == pytest.approx(0.9985)
    assert e.notes == ("Supersedes Python 3.10 (historical).",)
    assert t["python 3.8"].notes == ("Contradicts Python 3.12 (active).",)
    assert t["Python 3.11"].notes == ("Precedes Python 3.12 (active).",)
    assert e.fact_id == dr.fact_of["r09"]


def test_stale_entries_carry_the_reason(dr):
    (e,) = ui_model.timeline_entries(dr.store, "billing-api", "python_wheel_target", "global")
    assert e.state == "active" and "changed from 3.10 to 3.12" in e.stale_reason
    assert ui_model.timeline_entries(dr.store, "prod-server-1", "os", "global")[-1].stale_reason is None


def test_timeline_of_an_unknown_slot_is_empty(dr):
    assert ui_model.timeline_entries(dr.store, "nope", "x", "global") == []


# -- decision log ------------------------------------------------------------------

def test_decision_rows_describe_every_decision(dr):
    rows = ui_model.decision_rows(dr.store)
    assert len(rows) == 17 and [r["#"] for r in rows] == list(range(1, 18))
    r09 = rows[8]
    assert (r09["action"], r09["rule"], r09["LLM"]) == ("REPLACE", "R7-replace", "no")
    assert r09["new fact"] == "#9 Python 3.12" and r09["existing fact"] == "#1 Python 3.10"
    assert r09["when"] == "2026-03-01" and r09["reason"]
    r11 = rows[10]                                     # a pure corroboration creates no fact
    assert r11["action"] == "REJECT" and r11["new fact"] == "" and r11["existing fact"].startswith("#9")


# -- result cards ------------------------------------------------------------------

def test_cards_for_the_demo_steps_say_what_happened():
    run = demo.start()
    cards = {}
    for _ in range(17):
        rec, out = run.step()
        cards[rec["id"]] = ui_model.outcome_card(run.store, out)
    c = cards["r09"]
    assert (c.action, c.rule, c.color, c.status) == ("REPLACE", "R7-replace", "orange", "ACTIVE")
    assert c.affected == ["Supersedes #1 Python 3.10"]
    assert len(c.stale) == 1 and c.stale[0].startswith("#3 billing-api python_wheel_target") and "3.12" in c.stale[0]
    assert cards["r15"].color == "red" and cards["r15"].status == "DISPUTED"
    assert cards["r15"].affected == ["Contradicts #9 Python 3.12"]
    assert cards["r11"].color == "gray" and cards["r11"].affected == ["Corroborates #9 Python 3.12"]
    assert cards["r13"].affected == ["Truncates #1 Python 3.10", "Precedes #9 Python 3.12"]   # fixed role order
    assert cards["r01"].color == "green" and cards["r05"].color == "blue" and cards["r08"].color == "violet"
    assert all(c.reason and not c.used_llm for c in cards.values())


def test_a_card_resolves_the_facts_it_names_at_the_time_it_is_built():
    run = demo.start()
    for _ in range(9):
        run.step()
    _, out = run.steps[-1]
    assert ui_model.outcome_card(run.store, out).affected == ["Supersedes #1 Python 3.10"]


def test_matches_expected_compares_action_rule_and_status():
    run = demo.start()
    rec, out = run.step()
    assert ui_model.matches_expected(rec, out)
    assert not ui_model.matches_expected({"expected": {**rec["expected"], "rule": "R7-replace"}}, out)
    assert not ui_model.matches_expected({"expected": {**rec["expected"], "action": "REPLACE"}}, out)
    assert not ui_model.matches_expected({"expected": {**rec["expected"], "new_fact_status": "DISPUTED"}}, out)


def test_step_progress_reports_done_total_and_the_next_record():
    run = demo.start()
    assert ui_model.step_progress(run)[:2] == (0, 17) and ui_model.step_progress(run)[2]["id"] == "r01"
    run.run_all()
    assert ui_model.step_progress(run) == (17, 17, None)


# -- ingest ------------------------------------------------------------------------

def test_ingest_claim_registers_a_new_source_with_its_kind_defaults():
    store = Store()
    from memorymesh.engine import Engine
    engine = Engine(store)
    out = ui_model.ingest_claim(engine, Claim("web-1", "python_version", "Python 3.12", "pager-bot"),
                                kind="sensor", now="2026-01-01")
    assert out.action == "ADD" and store.get_source("pager-bot").trust == 0.85


def test_ingest_claim_keeps_an_existing_sources_trust():
    run = demo.start()
    ui_model.ingest_claim(run.engine, Claim("web-1", "os", "Ubuntu 24.04", "slack-random"),
                          kind="document", now="2026-05-15")           # the chosen kind is ignored
    assert run.store.get_source("slack-random").trust == 0.4


def test_ingest_text_extracts_then_decides_each_claim():
    run = demo.start()
    res = ui_model.ingest_text(run.engine, "prod-server-1 runs Python 3.10. Nice weather.",
                               "ops-runbook", kind="document", now="2026-05-15")
    assert [o.action for o in res.outcomes] == ["ADD"] and res.extraction.skipped == ("Nice weather.",)
    assert res.extraction.mode == "rules"


@pytest.mark.parametrize("text", ["", "   "])
def test_ingest_text_with_nothing_in_it_does_nothing(text):
    run = demo.start()
    res = ui_model.ingest_text(run.engine, text, "ops-runbook", kind="document", now="2026-05-15")
    assert res.outcomes == () and run.store.all_facts() == []


def test_ingest_text_passes_known_subjects_to_the_extractor():
    run = demo.start()
    ui_model.ingest_claim(run.engine, Claim("billing service", "python_version", "3.9", "ops-runbook"),
                          kind="document", now="2026-05-15")
    res = ui_model.ingest_text(run.engine, "The billing service now runs Python 3.12.", "ops-runbook",
                               kind="document", now="2026-05-16")
    assert res.extraction.claims[0].subject == "billing-service"


def test_parse_dependency_text():
    assert ui_model.parse_dependencies("prod-server-1.python_version") == (
        {"subject": "prod-server-1", "attribute": "python_version"},)
    assert ui_model.parse_dependencies("a.b, c.d (staging)") == (
        {"subject": "a", "attribute": "b"}, {"subject": "c", "attribute": "d", "context": "staging"})
    assert ui_model.parse_dependencies("") == ()
    with pytest.raises(ValueError, match="subject.attribute"):
        ui_model.parse_dependencies("nonsense")


# -- ask ---------------------------------------------------------------------------

def test_supporting_facts_table(dr):
    from memorymesh.retrieval import ask
    a = ask(dr.store, "What Python version does prod-server-1 run now?", now="2026-05-15")
    (row,) = ui_model.supporting_facts(dr.store, a)
    assert row["fact"] == "#9" and row["value"] == "Python 3.12" and row["status"] == "ACTIVE"
    assert row["interval"] == "since 2026-03-01" and row["confidence"] == "0.9985"
    assert row["sources"] == "migration-notice (0.9), corroborated by ops-runbook and monitoring-agent"
    assert ui_model.supporting_facts(dr.store, ask(dr.store, "Tell me something", now="2026-05-15")) == []


def test_parse_summary_lists_only_what_was_understood(dr):
    from memorymesh.retrieval import ask
    a = ask(dr.store, "What Python version did prod-server-1 run in January 2026?", now="2026-05-15")
    s = ui_model.parse_summary(a.query)
    assert s == {"intent": "AS_OF", "subject": "prod-server-1", "attribute": "python_version",
                 "range": "2026-01-01 to 2026-02-01", "parser": "keyword rules"}


# -- gaps found by mutation testing ------------------------------------------------

def test_ingest_text_uses_the_engines_llm_when_there_is_one(fake_llm):
    from memorymesh.engine import Engine
    fake_llm.when("Text:", {"facts": [{"subject": "web-1", "attribute": "os", "value": "Ubuntu 24.04"}]})
    store = Store()
    res = ui_model.ingest_text(Engine(store, llm=fake_llm), "anything at all", "ops-runbook",
                               kind="document", now="2026-05-15")
    assert res.extraction.mode == "llm" and [o.action for o in res.outcomes] == ["ADD"]
    assert store.all_facts()[0].subject == "web-1"


def test_parse_summary_names_the_parser_and_any_fallback(fake_llm):
    from memorymesh.query import ParsedQuery
    assert ui_model.parse_summary(ParsedQuery("CURRENT", "s", "a", mode="llm"))["parser"] == "LLM"
    q = ParsedQuery("CURRENT", "s", "a", fallback_reason="LLM unavailable: x")
    assert ui_model.parse_summary(q)["parser"] == "keyword rules (LLM unavailable: x)"
    assert ui_model.parse_summary(ParsedQuery("CURRENT", date="2026-01-20"))["date"] == "2026-01-20"
