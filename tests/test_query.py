"""Question parsing: LLM path and keyword/date fallback (PLAN.md §6.7, §11)."""
import pytest

from memorymesh import query
from memorymesh.llm import LLM, LLMError
from memorymesh.query import INTENTS, ParsedQuery, parse, parse_when

NOW = "2026-05-15"          # the demo's simulated clock
SUBJECTS = ["prod-server-1", "billing-api", "team"]


def q(text, **kw):
    kw.setdefault("now", NOW)
    return parse(text, **kw)


# -- every demo question -----------------------------------------------------------

def test_every_demo_question_parses_with_known_vocabulary(demo_questions):
    for item in demo_questions["questions"]:
        got = q(item["question"], known_subjects=SUBJECTS)
        assert got.as_dict() == item["expected_parse"], item["id"]
        assert got.mode == "rules" and got.problems == (), item["id"]


def test_every_demo_question_parses_with_no_vocabulary_at_all(demo_questions):
    """The parser must not depend on the store knowing the subjects yet."""
    for item in demo_questions["questions"]:
        assert q(item["question"]).as_dict() == item["expected_parse"], item["id"]


def test_demo_parse_dates_use_the_dataset_clock(demo_questions):
    assert demo_questions["_meta"]["now"] == NOW


# -- intents -----------------------------------------------------------------------

@pytest.mark.parametrize("text, intent", [
    ("What does prod-server-1 run now?", "CURRENT"),
    ("What Python version is prod-server-1 currently on?", "CURRENT"),
    ("What does prod-server-1 run today?", "CURRENT"),
    ("What Python did prod-server-1 run on 2026-01-20?", "AS_OF"),
    ("What was prod-server-1's Python version in January?", "AS_OF"),
    ("What Python did prod-server-1 use last year?", "AS_OF"),
    ("Show the history of prod-server-1's Python version", "HISTORY"),
    ("Give me the timeline for prod-server-1 python", "HISTORY"),
    ("How has prod-server-1's Python version changed over time?", "HISTORY"),
    ("Which Python did prod-server-1 previously run?", "HISTORY"),
    ("What was prod-server-1 formerly on?", "HISTORY"),
    ("Which facts are stale?", "STALE"),
    ("What might be outdated?", "STALE"),
    ("What is out of date?", "STALE"),
    ("Which facts need review?", "STALE"),
    ("Are there any conflicting facts?", "DISPUTED"),
    ("What is disputed?", "DISPUTED"),
    ("Which claims contradict each other?", "DISPUTED"),
    ("Where does the OS information for prod-server-1 come from?", "SOURCES"),
    ("What is the source of prod-server-1's Python version?", "SOURCES"),
    ("Who said prod-server-1 runs Python 3.12?", "SOURCES"),
    ("Which sources corroborate prod-server-1's Python version?", "SOURCES"),
])
def test_intent_keywords(text, intent):
    assert q(text).intent == intent


def test_stale_beats_everything_else_and_history_beats_dates():
    assert q("Which of prod-server-1's facts changed and are now outdated?").intent == "STALE"
    assert q("Show the history of prod-server-1's python in 2025").intent == "HISTORY"


def test_may_the_verb_is_not_the_month():
    p = q("Which facts may be outdated?")
    assert p.intent == "STALE" and p.date is None and p.range is None


def test_the_word_still_alone_does_not_make_it_stale():
    assert q("Does prod-server-1 still run Python 3.12?").intent == "CURRENT"


def test_intents_constant():
    assert INTENTS == ("CURRENT", "AS_OF", "HISTORY", "STALE", "DISPUTED", "SOURCES")


# -- dates (simulated clock 2026-05-15) --------------------------------------------

@pytest.mark.parametrize("text, date, rng", [
    ("on 2026-01-20", "2026-01-20", None),
    ("as of 2025-12-31?", "2025-12-31", None),
    ("in January 2026", None, ("2026-01-01", "2026-02-01")),
    ("during December 2025", None, ("2025-12-01", "2026-01-01")),
    ("in Jan 2026", None, ("2026-01-01", "2026-02-01")),
    ("in Sept 2025", None, ("2025-09-01", "2025-10-01")),
    ("in 2025", None, ("2025-01-01", "2026-01-01")),
    ("during 2026", None, ("2026-01-01", "2027-01-01")),
    ("on March 1, 2026", "2026-03-01", None),
    ("on March 1st 2026", "2026-03-01", None),
    ("on 1 March 2026", "2026-03-01", None),
    ("on March 1", "2026-03-01", None),                     # a day, not the month: the
    ("on January 20th?", "2026-01-20", None),               # preposition must not tip the tie
    ("on Jan 5", "2026-01-05", None),
    ("on 20 January 2026", "2026-01-20", None),
    ("last year", None, ("2025-01-01", "2026-01-01")),
    ("this year", None, ("2026-01-01", "2027-01-01")),
    ("last month", None, ("2026-04-01", "2026-05-01")),
    ("this month", None, ("2026-05-01", "2026-06-01")),
    ("yesterday", "2026-05-14", None),
    ("in January", None, ("2026-01-01", "2026-02-01")),     # most recent January not after now
    ("in May", None, ("2026-05-01", "2026-06-01")),         # the current month is this year's
    ("in December", None, ("2025-12-01", "2026-01-01")),    # December 2026 has not happened yet
    ("in February", None, ("2026-02-01", "2026-03-01")),
])
def test_parse_when(text, date, rng):
    got = parse_when(f"What did it run {text}", NOW)
    assert (got.date, got.range) == (date, rng)


@pytest.mark.parametrize("text", [
    "What does prod-server-1 run now?", "What is Python 3.12?", "Ubuntu 24.04 on prod-server-1",
    "What is the history of the python version?", "Which facts may be outdated?",
    "What did it run on 2026-13-45?",          # impossible date: ignored, not a crash
    "What did it run on the march migration?",  # a month inside a noun phrase is not a date
])
def test_parse_when_finds_nothing(text):
    got = parse_when(text, NOW)
    assert got.date is None and got.range is None


def test_impossible_date_is_reported_not_silently_dropped():
    p = q("What did prod-server-1 run on 2026-13-45?")
    assert p.date is None and any("date" in m for m in p.problems)


def test_dates_follow_the_clock_that_was_passed_never_the_wall_clock():
    assert parse_when("last year", "2030-01-01").range == ("2029-01-01", "2030-01-01")
    assert parse_when("in January", "2030-01-10").range == ("2030-01-01", "2030-02-01")
    assert parse_when("in January", "2030-01-10").range != parse_when("in January", "2026-05-15").range
    assert parse_when("last month", "2026-01-10").range == ("2025-12-01", "2026-01-01")   # year boundary
    assert parse_when("yesterday", "2026-03-01").date == "2026-02-28"


def test_first_date_in_the_text_wins():
    assert parse_when("on 2026-01-20 or 2026-02-01", NOW).date == "2026-01-20"


def test_iso_date_digits_are_not_misread_as_a_year():
    got = parse_when("What did it run in 2026-01-20?", NOW)     # 'in 2026' must not win over the full date
    assert (got.date, got.range) == ("2026-01-20", None)


def test_month_with_a_date_is_a_day_query_not_a_month():
    p = q("What did prod-server-1 run in January 2026?")
    assert p.date is None and p.range == ("2026-01-01", "2026-02-01")


def test_as_of_needs_a_date_or_range_and_current_has_none():
    assert q("What does prod-server-1 run?").date is None
    p = q("What Python did prod-server-1 run in 2025?")
    assert p.intent == "AS_OF" and p.range == ("2025-01-01", "2026-01-01") and p.date is None


# -- subject, attribute, context ---------------------------------------------------

@pytest.mark.parametrize("text, attribute", [
    ("What Python version does x-1 run?", "python_version"),
    ("What py version does x-1 run?", "python_version"),
    ("What python does x-1 run?", "python_version"),
    ("What OS does x-1 run?", "os"),
    ("What operating system does x-1 run?", "os"),
    ("What database does x-1 use?", "database"),
    ("Which DB does x-1 use?", "database"),
    ("What chat tools does x-1 use?", "chat_tools"),
    ("What messaging does x-1 use?", "chat_tools"),
    ("Which python wheel target does x-1 have?", "python_wheel_target"),
    ("What does x-1 run?", None),
])
def test_attribute_detection(text, attribute):
    assert q(text).attribute == attribute


def test_longest_attribute_phrase_wins():
    assert q("What is the python wheel target of billing-api?").attribute == "python_wheel_target"


def test_known_non_registry_attribute_is_matched():
    p = q("What is the retention period of billing-api?", known_attributes=["python_version", "retention_period"])
    assert p.attribute == "retention_period"


def test_attribute_words_inside_other_words_do_not_match():
    assert q("What does prod-server-1 compute with pythonic style?").attribute is None   # 'python' inside 'pythonic'
    assert q("Who posted this?").attribute is None                                      # 'os' inside 'posted'


@pytest.mark.parametrize("text, subject", [
    ("What Python does prod-server-1 run?", "prod-server-1"),
    ("What Python does prod-server-1's runtime use?", "prod-server-1"),
    ("What Python does prod server 1 run?", "prod-server-1"),
    ("What Python does PROD-SERVER-1 run?", "prod-server-1"),
    ("What database does billing-api use?", "billing-api"),
])
def test_subject_detection_with_known_subjects(text, subject):
    assert q(text, known_subjects=SUBJECTS).subject == subject


def test_longest_known_subject_wins():
    p = q("What Python does prod-server-10 run?", known_subjects=["prod-server-1", "prod-server-10"])
    assert p.subject == "prod-server-10"


def test_unknown_hyphenated_subject_is_still_reported_for_a_clear_miss_message():
    assert q("What Python does staging-db-9 run?").subject == "staging-db-9"


def test_time_phrases_are_not_subjects():
    assert q("What did it run mid-January?").subject is None


def test_known_subject_alias_via_slug():
    assert q("What Python does the billing service run?", known_subjects=["billing service"]).subject == "billing-service"


@pytest.mark.parametrize("text, context", [
    ("What database does billing-api use in staging?", "staging"),
    ("What database does billing-api use in production?", "production"),
    ("What database does billing-api use in prod?", "production"),
    ("What database does the staging billing-api use?", "staging"),
    ("What database does billing-api use in dev?", "development"),
    ("What database does billing-api use?", None),
    ("What Python does prod-server-1 run?", None),        # 'prod' inside a hostname
])
def test_context_detection(text, context):
    assert q(text).context == context


def test_known_contexts_extend_the_defaults():
    assert q("What database does billing-api use in eu-west?", known_contexts=["eu-west"]).context == "eu-west"
    assert q("What database does billing-api use in eu-west?").context is None


def test_team_subject_for_chat_questions_without_vocabulary():
    p = q("What chat tools do we use?")
    assert (p.subject, p.attribute) == ("team", "chat_tools")


# -- problems ----------------------------------------------------------------------

def test_unreadable_question_says_what_it_could_not_tell():
    p = q("Tell me something", known_subjects=SUBJECTS)
    assert p.subject is None and p.attribute is None and p.intent == "CURRENT"
    (msg,) = p.problems
    assert "subject" in msg and "prod-server-1" in msg and "billing-api" in msg


def test_attribute_without_subject_is_answerable_so_no_problem():
    assert q("What Python version is used?").problems == ()


def test_subject_without_attribute_is_answerable_so_no_problem():
    assert q("What does prod-server-1 run?").problems == ()


def test_global_intents_never_need_a_subject():
    assert q("Which facts are stale?").problems == ()
    assert q("Which facts about prod-server-1 are stale?").subject == "prod-server-1"


# -- LLM path ----------------------------------------------------------------------

def llm_answer(**kw):
    base = {"intent": "CURRENT", "subject": "prod-server-1", "attribute": "python_version",
            "context": None, "date": None}
    return {**base, **kw}


def test_llm_path_used_when_available(fake_llm):
    fake_llm.when("Question:", llm_answer(intent="HISTORY"))
    p = q("whatever", llm=fake_llm)
    assert p.mode == "llm" and p.fallback_reason is None
    assert p.as_dict() == {"intent": "HISTORY", "subject": "prod-server-1", "attribute": "python_version",
                           "context": None, "date": None, "range": None}


def test_llm_prompt_carries_question_clock_and_vocabulary(fake_llm):
    fake_llm.when("Question:", llm_answer())
    q("Zork question?", llm=fake_llm, known_subjects=["prod-server-1", "billing-api"],
      known_attributes=["python_version", "os"])
    (prompt,) = fake_llm.prompts
    for needle in ("Zork question?", NOW, "prod-server-1", "billing-api", "python_version", "os", "AS_OF"):
        assert needle in prompt


def test_llm_output_is_normalized(fake_llm):
    fake_llm.when("Question:", llm_answer(intent="as_of", subject="Prod Server 1", attribute="Py Version",
                                          context="Staging", date="2026-01-20"))
    p = q("x", llm=fake_llm)
    assert (p.intent, p.subject, p.attribute, p.context, p.date) == \
        ("AS_OF", "prod-server-1", "python_version", "staging", "2026-01-20")


def test_deterministic_dates_beat_llm_dates(fake_llm):
    fake_llm.when("Question:", llm_answer(intent="AS_OF", date="2024-02-02"))
    p = q("What did prod-server-1 run in January 2026?", llm=fake_llm)
    assert p.date is None and p.range == ("2026-01-01", "2026-02-01")


def test_llm_date_is_used_when_rules_find_none(fake_llm):
    fake_llm.when("Question:", llm_answer(intent="AS_OF", date="2026-01-20"))
    assert q("what about the day the trial began", llm=fake_llm).date == "2026-01-20"


def test_rule_date_upgrades_a_llm_current_to_as_of(fake_llm):
    fake_llm.when("Question:", llm_answer(intent="CURRENT"))
    p = q("What did prod-server-1 run on 2026-01-20?", llm=fake_llm)
    assert p.intent == "AS_OF" and p.date == "2026-01-20"


def test_llm_as_of_without_any_date_falls_back(fake_llm):
    fake_llm.when("Question:", llm_answer(intent="AS_OF", date=None))
    p = q("What does prod-server-1 run now?", llm=fake_llm)
    assert p.mode == "rules" and p.intent == "CURRENT" and p.fallback_reason


def test_llm_unavailable_degrades_to_rules(fake_llm):
    p = q("What does prod-server-1 run now?", llm=fake_llm)    # unscripted FakeLLM
    assert p.mode == "rules" and "unavailable" in p.fallback_reason.lower() and p.intent == "CURRENT"


def test_llm_error_degrades_to_rules():
    class Broken(LLM):
        def __init__(self):
            super().__init__("replay", cache_path="/nonexistent/c.json")

        def call_json(self, prompt):
            raise LLMError("bad json")

    p = q("Which facts are stale?", llm=Broken())
    assert p.mode == "rules" and p.intent == "STALE" and "bad json" in p.fallback_reason


@pytest.mark.parametrize("payload", [
    {}, {"intent": "FORECAST"}, {"intent": None}, {"intent": 7}, llm_answer(date="soon"),
    llm_answer(subject=["a"]), llm_answer(context=5),
])
def test_llm_unusable_answer_degrades_to_rules(fake_llm, payload):
    fake_llm.when("Question:", payload)
    p = q("Which facts are stale?", llm=fake_llm)
    assert p.mode == "rules" and p.intent == "STALE" and p.fallback_reason


def test_provider_none_is_not_a_fallback():
    class Spy(LLM):
        def call_json(self, prompt):
            raise AssertionError("must not be called")

    p = q("What does prod-server-1 run now?", llm=Spy("none"))
    assert p.mode == "rules" and p.fallback_reason is None
    assert q("What does prod-server-1 run now?", llm=None).mode == "rules"


def test_problems_apply_to_llm_answers_too(fake_llm):
    fake_llm.when("Question:", llm_answer(subject=None, attribute=None))
    assert q("hmm", llm=fake_llm, known_subjects=SUBJECTS).problems


# -- misc --------------------------------------------------------------------------

def test_now_must_be_a_valid_date():
    with pytest.raises(ValueError):
        parse("What does prod-server-1 run?", now="today")


def test_empty_question_is_a_problem_not_a_crash():
    p = q("   ")
    assert p.intent == "CURRENT" and p.problems


def test_parsed_query_dict_uses_lists_for_range():
    assert ParsedQuery("AS_OF", "s", "a", None, None, ("2026-01-01", "2026-02-01")).as_dict()["range"] == \
        ["2026-01-01", "2026-02-01"]


def test_day_without_year_answers_for_that_day_not_the_month(demo_facts):
    from memorymesh import demo
    from memorymesh.retrieval import ask
    store = demo.run(demo_facts).store
    a = ask(store, "What Python version did prod-server-1 run on January 5?", now=NOW)
    assert (a.query.date, a.answer) == ("2026-01-05", "Python 3.10")


# -- open-ended dates are refused, never answered as "in" ---------------------------

@pytest.mark.parametrize("text", [
    "What Python version did prod-server-1 run before March 2026?",
    "What Python version did prod-server-1 run after January 2026?",
    "What Python version has prod-server-1 run since March?",
    "What Python version did prod-server-1 run between January and March 2026?",
    "What Python version did prod-server-1 run before 2026?",
    "What Python version did prod-server-1 run until 2026-01-20?",
    "What Python version did prod-server-1 run from 1 January 2026?",
    "What Python version did prod-server-1 run prior to Feb 2026?",
])
def test_open_ended_dates_are_refused(text, demo_facts):
    p = q(text, known_subjects=SUBJECTS)
    assert p.date is None and p.range is None
    assert any("not" in m and "day, a month or a year" in m for m in p.problems), p.problems
    from memorymesh import demo
    from memorymesh.retrieval import ask
    a = ask(demo.run(demo_facts).store, text, now=NOW)
    assert not a.ok and "Python" not in a.answer


@pytest.mark.parametrize("text", [
    "Where does the information about prod-server-1's Python version come from?",
    "What Python version did prod-server-1 run as of 2025-12-31?",
    "What Python version did prod-server-1 run in March 2026?",
    "Which facts were reported by monitoring-agent?",
])
def test_ordinary_prepositions_are_not_open_ended(text):
    assert not any("day, a month or a year" in m for m in q(text, known_subjects=SUBJECTS).problems)


def test_stale_and_disputed_questions_ignore_open_ended_dates():
    assert q("Which facts are stale since March?").problems == ()
