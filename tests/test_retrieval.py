"""Context-aware retrieval and templated answers (PLAN.md §6.7)."""
import pytest

from memorymesh import demo, retrieval
from memorymesh.engine import Claim, Engine
from memorymesh.query import ParsedQuery
from memorymesh.retrieval import Answer, answer, ask
from memorymesh.scoring import score
from memorymesh.store import Store

NOW = "2026-05-15"


@pytest.fixture(scope="module")
def dr():
    return demo.run()


def A(dr, text, **kw):
    return ask(dr.store, text, now=NOW, **kw)


# -- the 12 demo questions ---------------------------------------------------------

def test_every_demo_question_is_answered_correctly(dr, demo_questions):
    for item in demo_questions["questions"]:
        a = A(dr, item["question"])
        s = score(a.answer, item["expected"], item["forbidden"])
        assert s.correct, (item["id"], a.answer, s)
        assert a.ok and a.query.as_dict() == item["expected_parse"], item["id"]


EXACT = {
    "q01": "Python 3.12",
    "q02": "Python 3.11",
    "q03": "Python 3.10",
    "q04": "Python 3.10, Python 3.11",
    "q05": "Python 3.10 (2025-11-01 to 2026-01-15); Python 3.11 (2026-01-15 to 2026-03-01); "
           "Python 3.12 (since 2026-03-01)",
    "q06": "billing-api python_wheel_target: 3.10",
    "q07": "prod-server-1 python_version: python 3.8 (source: slack-random)",   # shown as the source wrote it
    "q08": "production: Postgres 15.4 with pgvector; staging: Postgres 15.4",
    "q09": "Postgres 15.4",
    "q10": "Slack, Discord",
    "q11": "Ubuntu 24.04",
    "q12": "Python 3.12: migration-notice (0.9), corroborated by ops-runbook and monitoring-agent",
}


def test_short_answers_have_the_documented_shape(dr, demo_questions):
    got = {i["id"]: A(dr, i["question"]).answer for i in demo_questions["questions"]}
    assert got == EXACT


def test_answers_cite_the_fact_ids_they_are_built_from(dr):
    a = A(dr, "What Python version does prod-server-1 run now?")
    assert a.fact_ids == (dr.fact_of["r09"],)
    a = A(dr, "What Python version did prod-server-1 run in January 2026?")
    assert a.fact_ids == (dr.fact_of["r01"], dr.fact_of["r13"])


def test_asking_never_changes_the_memory(dr, demo_questions):
    before = (dr.store.all_facts(), dr.store.decisions(), dr.store.links(), dr.store.all_dependencies())
    for item in demo_questions["questions"]:
        A(dr, item["question"])
    assert before == (dr.store.all_facts(), dr.store.decisions(), dr.store.links(), dr.store.all_dependencies())


# -- explanations ------------------------------------------------------------------

def test_current_explanation_gives_validity_sources_lineage_and_the_dispute(dr):
    e = A(dr, "What Python version does prod-server-1 run now?").explanation
    assert "Valid since 2026-03-01." in e
    assert "Source: migration-notice (0.9), corroborated by ops-runbook and monitoring-agent." in e
    assert "Supersedes Python 3.10 (historical)." in e
    assert "Disputed, not counted: python 3.8" in e and "slack-random" in e


def test_modify_explains_refinement(dr):
    e = A(dr, "What database does billing-api use in production?").explanation
    assert "Refines Postgres (historical)." in e


def test_as_of_explanation_shows_the_interval(dr):
    e = A(dr, "What Python version did prod-server-1 run on 2026-01-20?").explanation
    assert "Valid 2026-01-15 to 2026-03-01." in e and "eng-wiki" in e


def test_multi_fact_explanations_name_each_fact(dr):
    e = A(dr, "What chat tools does the team use?").explanation
    assert "Slack: Valid since 2025-11-10." in e and "Discord: Valid since 2026-01-08." in e
    assert "team-lead (0.7)" in e


def test_sources_explanation_quotes_every_source_with_trust_and_wording(dr):
    a = A(dr, "Where does the information about prod-server-1's Python version come from?")
    e = a.explanation
    assert 'migration-notice (trust 0.9, 2026-03-01): "prod-server-1 was migrated to Python 3.12 today."' in e
    assert 'ops-runbook (trust 0.9, 2026-03-05): "Runbook update: confirmed prod-server-1 py version is 3.12."' in e
    assert "monitoring-agent (trust 0.85, 2026-05-02)" in e
    assert "slack-random" in e and "not counted" in e.lower()          # disclosed in the explanation only
    assert "slack-random" not in a.answer


def test_sources_with_a_date_use_the_fact_true_then(dr):
    a = A(dr, "Where does the Python version of prod-server-1 on 2026-01-20 come from?")
    assert a.query.intent == "SOURCES" and a.query.date == "2026-01-20"
    assert a.answer == "Python 3.11: eng-wiki (0.85)"


def test_history_explanation_shows_lineage(dr):
    e = A(dr, "What is the history of prod-server-1's Python version?").explanation
    assert "Python 3.12" in e and "Supersedes Python 3.10 (historical)." in e
    assert "Python 3.11" in e and "eng-wiki" in e
    assert "3.8" not in e                                              # the disputed claim is not history


def test_disputed_explanation_compares_with_the_active_value(dr):
    e = A(dr, "Is any information disputed?").explanation
    assert "python 3.8" in e and "slack-random (0.4)" in e
    assert "Python 3.12" in e and "migration-notice" in e              # what it contradicts
    assert "kept out of active memory" in e


def test_stale_explanation_gives_the_reason(dr):
    e = A(dr, "Which facts might be outdated?").explanation
    assert "billing-api python_wheel_target" in e
    assert "Depends on prod-server-1.python_version (global), which changed from 3.10 to 3.12 on 2026-03-01" in e


def test_stale_facts_carry_a_warning_into_other_answers(dr):
    a = A(dr, "What Python wheel target does billing-api have?")
    assert a.answer == "3.10"
    (w,) = a.warnings
    assert "3.10" in w and "may be outdated" in w and "3.12" in w
    assert "may be outdated" in a.explanation.lower()
    assert A(dr, "What Python version does prod-server-1 run now?").warnings == ()


# -- scoping: subject, attribute, context ------------------------------------------

def test_subject_only_lists_each_attribute(dr):
    a = A(dr, "What does prod-server-1 run?")
    assert a.answer == "os: Ubuntu 24.04; python_version: Python 3.12"


def test_context_falls_back_to_the_global_value_and_says_so(dr):
    a = A(dr, "What Python version does prod-server-1 run in staging?")
    assert a.ok and a.answer == "Python 3.12"
    assert "no staging-specific value" in a.explanation.lower()


def test_requested_context_wins_over_global(dr):
    assert A(dr, "What database does billing-api use in production?").answer == "Postgres 15.4 with pgvector"


def test_context_with_nothing_to_fall_back_on_is_a_clear_miss(dr):
    a = A(dr, "What database does billing-api use in development?")
    assert not a.ok and "development" in a.answer and "production" in a.answer and "staging" in a.answer


def two_subjects():
    store = Store()
    for name, kind in (("ops-runbook", "document"), ("eng-wiki", "document")):
        store.add_source(name, kind)
    e = Engine(store)
    for subject, attr, value, ctx in [("web-1", "python_version", "Python 3.11", None),
                                      ("web-2", "python_version", "Python 3.12", None),
                                      ("web-2", "os", "Ubuntu 24.04", None),
                                      ("web-1", "retention_period", "30 days", None)]:
        e.ingest(Claim(subject=subject, attribute=attr, value=value, source="ops-runbook", context=ctx),
                 now="2026-01-01")
    return store


def test_attribute_only_is_answered_across_subjects_with_labels():
    a = ask(two_subjects(), "What Python version is used?", now=NOW)
    assert a.answer == "web-1: Python 3.11; web-2: Python 3.12"


def test_attribute_and_subject_labels_combine():
    a = answer(two_subjects(), ParsedQuery("CURRENT"))
    assert a.answer.startswith("web-1 python_version: Python 3.11; web-1 retention_period: 30 days;")


def test_attributes_stored_but_not_in_the_registry_are_understood():
    a = ask(two_subjects(), "What is the retention period of web-1?", now=NOW)
    assert a.answer == "30 days"


# -- misses and refusals -----------------------------------------------------------

def test_unknown_subject_names_the_known_ones(dr):
    a = A(dr, "What Python version does staging-db-9 run?")
    assert not a.ok and a.fact_ids == ()
    assert "staging-db-9" in a.answer and "prod-server-1" in a.answer and "billing-api" in a.answer


def test_known_subject_without_that_attribute_lists_what_it_has(dr):
    a = A(dr, "What database does prod-server-1 use?")
    assert not a.ok and "os" in a.answer and "python_version" in a.answer


def test_attribute_nobody_has(dr):
    a = A(dr, "What chat tools does billing-api use?")
    assert not a.ok and "billing-api" in a.answer and "database" in a.answer and "python_wheel_target" in a.answer


def test_date_before_the_first_fact(dr):
    a = A(dr, "What Python version did prod-server-1 run on 2025-10-01?")
    assert not a.ok and "2025-10-01" in a.answer and "2025-11-01" in a.explanation


def test_unreadable_questions_are_refused_with_the_parser_message(dr):
    a = A(dr, "Tell me something")
    assert not a.ok and a.answer == a.query.problems[0] and "prod-server-1" in a.answer


def test_unreadable_date_is_refused_not_guessed(dr):
    a = A(dr, "What Python version did prod-server-1 run on 2026-13-45?")
    assert not a.ok and "2026-13-45" in a.answer


def test_nothing_stale_or_disputed_is_still_an_answer():
    store = two_subjects()
    for text, phrase in (("Which facts are outdated?", "Nothing is flagged"),
                         ("Is any information disputed?", "Nothing is disputed")):
        a = ask(store, text, now=NOW)
        assert a.ok and a.fact_ids == () and phrase in a.answer


def test_history_and_current_on_an_empty_store_say_so():
    a = ask(Store(), "What Python version does prod-server-1 run?", now=NOW)
    assert not a.ok and "no facts" in a.answer.lower()


# -- history -----------------------------------------------------------------------

def test_history_is_filtered_by_a_range(dr):
    a = A(dr, "Show the history of prod-server-1's Python version in 2025")
    assert a.answer == "Python 3.10 (2025-11-01 to 2026-01-15)"


def test_history_leaves_out_disputed_but_current_lists_it_only_in_the_explanation(dr):
    assert "3.8" not in A(dr, "What is the history of prod-server-1's Python version?").answer
    assert "3.8" not in A(dr, "What Python version does prod-server-1 run now?").answer


# -- answer() on a hand-built query ------------------------------------------------

def test_answer_accepts_a_parsed_query_directly(dr):
    a = answer(dr.store, ParsedQuery("CURRENT", "prod-server-1", "os"))
    assert a.answer == "Ubuntu 24.04" and a.query.intent == "CURRENT"


def test_answer_for_a_single_day_and_a_range_agree_on_a_one_day_range(dr):
    day = answer(dr.store, ParsedQuery("AS_OF", "prod-server-1", "python_version", date="2026-01-20"))
    rng = answer(dr.store, ParsedQuery("AS_OF", "prod-server-1", "python_version",
                                       range=("2026-01-20", "2026-01-21")))
    assert day.answer == rng.answer == "Python 3.11"


def test_as_of_includes_the_start_and_excludes_the_end_of_an_interval(dr):
    on = lambda d: answer(dr.store, ParsedQuery("AS_OF", "prod-server-1", "python_version", date=d)).answer
    assert on("2026-01-14") == "Python 3.10" and on("2026-01-15") == "Python 3.11"
    assert on("2026-02-28") == "Python 3.11" and on("2026-03-01") == "Python 3.12"


def test_ask_validates_the_clock(dr):
    with pytest.raises(ValueError):
        ask(dr.store, "What does prod-server-1 run?", now="today")


def test_ask_passes_the_llm_through_to_the_parser(dr, fake_llm):
    fake_llm.when("Question:", {"intent": "CURRENT", "subject": "prod-server-1", "attribute": "os",
                                "context": None, "date": None})
    a = ask(dr.store, "whatever", now=NOW, llm=fake_llm)
    assert a.answer == "Ubuntu 24.04" and a.query.mode == "llm"
    assert "prod-server-1" in fake_llm.prompts[0]          # the vocabulary came from the store


# -- gaps found by mutation testing ------------------------------------------------

def test_history_with_a_date_keeps_only_what_covers_it(dr):
    a = A(dr, "Show the history of prod-server-1's Python version on 2026-01-20")
    assert a.query.intent == "HISTORY" and a.query.date == "2026-01-20"
    assert a.answer == "Python 3.11 (2026-01-15 to 2026-03-01)"


def test_current_explanation_is_exactly_the_facts_own_lineage(dr):
    """Links pointing AT a fact (r13 precedes it, r15 contradicts it) are not its own lineage."""
    e = A(dr, "What Python version does prod-server-1 run now?").explanation
    assert e == ("Valid since 2026-03-01. Source: migration-notice (0.9), corroborated by ops-runbook "
                 "and monitoring-agent. Supersedes Python 3.10 (historical).\n"
                 "Disputed, not counted: python 3.8 claimed by slack-random (0.4).")


def test_a_hand_built_as_of_without_a_date_is_refused(dr):
    a = answer(dr.store, ParsedQuery("AS_OF", "prod-server-1", "python_version"))
    assert not a.ok and "date" in a.answer


def test_stale_and_disputed_can_be_scoped_to_a_subject(dr):
    assert "billing-api" in A(dr, "Which facts about billing-api are outdated?").answer
    assert "Nothing is flagged" in A(dr, "Which facts about prod-server-1 are outdated?").answer
    assert "python 3.8" in A(dr, "Is anything about prod-server-1 disputed?").answer
    assert "Nothing is disputed" in A(dr, "Is anything about billing-api disputed?").answer


def test_stale_and_disputed_can_be_scoped_to_a_context(dr):
    assert "Nothing is flagged" in A(dr, "Which billing-api facts in staging are outdated?").answer
    assert "billing-api" in A(dr, "Which billing-api facts are outdated?").answer


def test_a_stale_fact_that_was_replaced_is_no_longer_listed():
    store = Store()
    for name in ("ops-runbook", "eng-wiki"):
        store.add_source(name, "document")
    e = Engine(store)
    e.ingest(Claim("web-1", "python_version", "Python 3.10", "ops-runbook"), now="2026-01-01")
    e.ingest(Claim("api", "python_wheel_target", "3.10", "eng-wiki",
                   depends_on=({"subject": "web-1", "attribute": "python_version"},)), now="2026-01-02")
    e.ingest(Claim("web-1", "python_version", "Python 3.12", "ops-runbook"), now="2026-02-01")
    assert "api python_wheel_target: 3.10" in ask(store, "Which facts are outdated?", now=NOW).answer
    e.ingest(Claim("api", "python_wheel_target", "3.12", "eng-wiki"), now="2026-03-01")   # fixed
    assert any(f.stale_reason for f in store.all_facts())                  # the old row keeps its flag
    assert ask(store, "Which facts are outdated?", now=NOW).answer.startswith("Nothing is flagged")


def test_disputed_lists_every_source_of_the_claim():
    store = Store()
    store.add_source("ops-runbook", "document", 0.9)
    store.add_source("chat-a", "chat", 0.2)
    store.add_source("chat-b", "chat", 0.2)
    e = Engine(store)
    e.ingest(Claim("web-1", "python_version", "Python 3.12", "ops-runbook"), now="2026-01-01")
    e.ingest(Claim("web-1", "python_version", "Python 3.8", "chat-a"), now="2026-02-01")
    e.ingest(Claim("web-1", "python_version", "Python 3.8", "chat-b"), now="2026-02-02")
    a = ask(store, "Is any information disputed?", now=NOW)
    assert a.answer == "web-1 python_version: Python 3.8 (source: chat-a, chat-b)"


def test_contexts_that_only_the_store_knows_are_understood():
    store = Store()
    store.add_source("eng-wiki", "document")
    e = Engine(store)
    e.ingest(Claim("web-1", "database", "Postgres", "eng-wiki", context="eu-west"), now="2026-01-01")
    e.ingest(Claim("web-1", "database", "MySQL", "eng-wiki", context="us-east"), now="2026-01-01")
    a = ask(store, "What database does web-1 use in eu-west?", now=NOW)
    assert a.answer == "Postgres"


def test_stale_can_be_scoped_to_an_attribute(dr):
    assert "Nothing is flagged" in A(dr, "Which billing-api database facts are outdated?").answer
    assert "python_wheel_target" in A(dr, "Which billing-api python wheel target facts are outdated?").answer


# -- the UI's optional "as of" date ------------------------------------------------

def test_as_of_picker_turns_a_current_question_into_a_dated_one(dr):
    a = ask(dr.store, "What Python version does prod-server-1 run?", now=NOW, as_of="2026-01-20")
    assert a.answer == "Python 3.11" and a.query.intent == "AS_OF" and a.query.date == "2026-01-20"


def test_as_of_picker_beats_a_date_typed_in_the_question(dr):
    a = ask(dr.store, "What Python version did prod-server-1 run in December 2025?", now=NOW, as_of="2026-01-20")
    assert a.answer == "Python 3.11" and a.query.range is None


def test_as_of_picker_filters_history_and_leaves_stale_and_disputed_alone(dr):
    h = ask(dr.store, "What is the history of prod-server-1's Python version?", now=NOW, as_of="2026-01-20")
    assert h.answer == "Python 3.11 (2026-01-15 to 2026-03-01)"
    s = ask(dr.store, "Which facts might be outdated?", now=NOW, as_of="2026-01-20")
    assert s.query.intent == "STALE" and "billing-api" in s.answer


@pytest.mark.parametrize("question", ["What does prod-server-1 run?", "Which facts might be outdated?"])
def test_as_of_picker_is_validated_for_every_intent(dr, question):
    with pytest.raises(ValueError):
        ask(dr.store, question, now=NOW, as_of="soon")


def test_as_of_picker_does_not_rescue_an_unreadable_question(dr):
    a = ask(dr.store, "Tell me something", now=NOW, as_of="2026-01-20")
    assert not a.ok and "subject" in a.answer and a.query.intent == "CURRENT"   # not turned into AS_OF


def test_lineage_is_public_and_lists_only_the_facts_own_links(dr):
    r09 = dr.store.get_fact(dr.fact_of["r09"])
    assert retrieval.lineage(dr.store, r09) == ["Supersedes Python 3.10 (historical)."]
    r15 = dr.store.get_fact(dr.fact_of["r15"])
    assert retrieval.lineage(dr.store, r15) == ["Contradicts Python 3.12 (active)."]
