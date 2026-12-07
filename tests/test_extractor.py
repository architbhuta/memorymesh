"""Extraction: structured form, rule-based fallback, LLM path with degradation (PLAN.md §6.1, §11)."""
import pytest

from memorymesh import extractor
from memorymesh.engine import Claim, Engine
from memorymesh.extractor import ExtractionError, extract, extract_rules, from_structured
from memorymesh.llm import LLM, LLMError
from memorymesh.normalize import norm_attribute, norm_context, norm_subject, norm_value
from memorymesh.store import Store

NOW = "2026-03-01"


# -- structured form ---------------------------------------------------------------

def test_structured_builds_a_claim():
    c = from_structured("prod-server-1", "python_version", "Python 3.12", "ops-runbook",
                        context="production", date="2026-03-01", raw_text="moved to 3.12")
    assert c == Claim(subject="prod-server-1", attribute="python_version", value="Python 3.12",
                      source="ops-runbook", context="production", effective_date="2026-03-01",
                      raw_text="moved to 3.12", depends_on=())


def test_structured_strips_whitespace_and_blank_context_is_none():
    c = from_structured("  prod-server-1 ", " os ", "  Ubuntu 24.04 ", " team-lead ", context="   ")
    assert (c.subject, c.attribute, c.value, c.source) == ("prod-server-1", "os", "Ubuntu 24.04", "team-lead")
    assert c.context is None and c.effective_date is None


@pytest.mark.parametrize("field", ["subject", "attribute", "value", "source"])
@pytest.mark.parametrize("bad", ["", "   ", None])
def test_structured_requires_each_mandatory_field(field, bad):
    args = dict(subject="s", attribute="a", value="v", source="src")
    args[field] = bad
    with pytest.raises(ExtractionError, match=field):
        from_structured(**args)


@pytest.mark.parametrize("bad", ["2026-13-01", "2026-3-1", "March 1", "not a date", 20260301])
def test_structured_rejects_bad_dates(bad):
    with pytest.raises(ExtractionError, match="date"):
        from_structured("s", "a", "v", "src", date=bad)


def test_structured_blank_date_means_no_date():
    assert from_structured("s", "a", "v", "src", date="  ").effective_date is None


def test_structured_depends_on_is_validated_and_frozen():
    c = from_structured("billing-api", "python_wheel_target", "3.10", "eng-wiki",
                        depends_on=[{"subject": "prod-server-1", "attribute": "python_version"},
                                    {"subject": "x", "attribute": "y", "context": "staging"}])
    assert isinstance(c.depends_on, tuple)
    assert c.depends_on[0] == {"subject": "prod-server-1", "attribute": "python_version"}
    assert c.depends_on[1]["context"] == "staging"


@pytest.mark.parametrize("dep", [{"subject": "x"}, {"attribute": "y"}, {"subject": " ", "attribute": "y"},
                                 "prod-server-1", None])
def test_structured_rejects_malformed_dependency(dep):
    with pytest.raises(ExtractionError, match="depends_on"):
        from_structured("s", "a", "v", "src", depends_on=[dep])


def test_structured_matches_every_demo_record(demo_facts):
    for rec in demo_facts["records"]:
        f = rec["fact"]
        got = from_structured(f["subject"], f["attribute"], f["value"], rec["source"],
                              context=f.get("context"), date=f.get("effective_date"),
                              raw_text=rec["raw_text"], depends_on=rec.get("depends_on") or ())
        want = Claim.from_record(rec)
        no_none = tuple({k: v for k, v in d.items() if v is not None} for d in want.depends_on)
        assert got == Claim(**{**want.__dict__, "depends_on": no_none}), rec["id"]


# -- rule-based fallback -----------------------------------------------------------

def one(text, **kw):
    res = extract_rules(text, "src", now=kw.pop("now", NOW), **kw)
    assert len(res.claims) == 1, (text, res)
    return res.claims[0]


def key(c):
    attr = norm_attribute(c.attribute)
    return (norm_subject(c.subject), attr, norm_value(c.value, attr), norm_context(c.context))


def test_rules_python_version():
    c = one("prod-server-1 runs Python 3.10.")
    assert key(c) == ("prod-server-1", "python_version", "3.10", "global")
    assert c.source == "src" and c.raw_text == "prod-server-1 runs Python 3.10."


@pytest.mark.parametrize("text, version", [
    ("Heartbeat from prod-server-1: python=3.12.0", "3.12"),
    ("Runbook update: confirmed prod-server-1 py version is 3.12.", "3.12"),
    ("pretty sure prod-server-1 is on python 3.8 now lol", "3.8"),
])
def test_rules_python_phrasings(text, version):
    assert key(one(text)) == ("prod-server-1", "python_version", version, "global")


def test_rules_os_and_database_and_context():
    assert key(one("As part of the same migration, prod-server-1 was upgraded to Ubuntu 24.04.")) == \
        ("prod-server-1", "os", "ubuntu 24.04", "global")
    assert key(one("In production, billing-api uses Postgres.")) == \
        ("billing-api", "database", "postgres", "production")
    assert key(one("Staging billing-api has moved to Postgres 15.4 as well.")) == \
        ("billing-api", "database", "postgres 15.4", "staging")
    assert key(one("billing-api's production database is Postgres 15.4 with pgvector.")) == \
        ("billing-api", "database", "postgres 15.4 with pgvector", "production")


def test_rules_prod_inside_a_hostname_is_not_a_context():
    assert one("prod-server-1 runs Python 3.10.").context is None


def test_rules_chat_tools_and_team_subject():
    assert key(one("The team uses Slack for chat.")) == ("team", "chat_tools", "slack", "global")
    assert key(one("We also started using Discord for community chat.")) == \
        ("team", "chat_tools", "discord", "global")


def test_rules_several_chat_tools_make_several_claims():
    res = extract_rules("The team uses Slack and Discord.", "src", now=NOW)
    assert sorted(key(c)[2] for c in res.claims) == ["discord", "slack"]


def test_rules_wheel_sentence_is_not_a_python_version_claim():
    c = one("billing-api is pinned to wheels built for Python 3.10, matching prod-server-1.")
    assert key(c) == ("billing-api", "python_wheel_target", "3.10", "global")


def test_rules_dates():
    assert one("prod-server-1 was migrated to Python 3.12 today.").effective_date == NOW
    assert one("prod-server-1 reported Python 3.10 on 2025-12-01.").effective_date == "2025-12-01"
    assert one("prod-server-1 runs Python 3.11.").effective_date is None
    assert one("prod-server-1 was moved to Python 3.12 yesterday.", now="2026-03-01").effective_date == "2026-02-28"


def test_rules_impossible_date_in_text_is_ignored_not_crashing():
    assert one("prod-server-1 reported Python 3.10 on 2025-13-45.").effective_date is None


def test_rules_month_name_with_hyphen_is_not_a_subject():
    c = one("Postmortem note: from mid-January until the March migration, prod-server-1 ran Python 3.11.")
    assert c.subject == "prod-server-1"


@pytest.mark.parametrize("text", [
    "During the january-march window, prod-server-1 ran Python 3.11.",   # only the month guard
    "In mid-2026, prod-server-1 runs Python 3.11.",                      # only the prefix guard
])
def test_rules_hyphenated_time_phrases_are_not_subjects(text):
    assert one(text).subject == "prod-server-1"


@pytest.mark.parametrize("text", [
    "prod-server-1 runs Python 3.10.", "The prod-db-1 host runs Python 3.10.", "dev-box runs Python 3.10.",
    "prod-1 runs Python 3.10.", "server-prod runs Python 3.10.",
])
def test_rules_context_word_inside_a_hostname_is_not_a_context(text):
    assert one(text).context is None


def test_rules_known_subjects_win_over_guessing():
    c = one("The billing service now runs Python 3.9.", known_subjects=["billing service"])
    assert norm_subject(c.subject) == "billing-service"


def test_rules_multiple_sentences():
    text = "prod-server-1 runs Python 3.12. It was upgraded to Ubuntu 24.04!\nbilling-api uses SQLite."
    res = extract_rules(text, "src", now=NOW)
    assert [key(c)[:3] for c in res.claims] == [
        ("prod-server-1", "python_version", "3.12"),
        ("billing-api", "database", "sqlite"),
    ]
    assert res.skipped == ("It was upgraded to Ubuntu 24.04!",)   # "It" names no subject


def test_rules_skip_what_they_cannot_read_instead_of_guessing():
    res = extract_rules("Nice weather today. It runs Python 3.12. prod-server-1 is great.", "src", now=NOW)
    assert res.claims == ()
    assert len(res.skipped) == 3
    assert res.mode == "rules"


def test_rules_empty_text():
    res = extract_rules("   ", "src", now=NOW)
    assert res.claims == () and res.skipped == ()


def test_rules_validate_now():
    with pytest.raises(ValueError):
        extract_rules("prod-server-1 runs Python 3.10.", "src", now="today")


DATE_KNOWN = {"r09", "r14"}  # records whose text states the date


def test_rules_read_every_demo_record_the_dataset_can_state(demo_facts):
    for rec in demo_facts["records"]:
        res = extract_rules(rec["raw_text"], rec["source"], now=rec["observed_at"])
        assert len(res.claims) == 1, (rec["id"], res)
        got, f = res.claims[0], rec["fact"]
        want = (norm_subject(f["subject"]), norm_attribute(f["attribute"]),
                norm_value(f["value"], norm_attribute(f["attribute"])), norm_context(f.get("context")))
        assert key(got) == want, rec["id"]
        assert got.source == rec["source"]
        if rec["id"] in DATE_KNOWN:
            assert got.effective_date == f["effective_date"], rec["id"]


def test_rules_claims_flow_into_the_engine():
    store = Store()
    store.add_source("ops-runbook", "document")
    engine = Engine(store)
    for text, expected in [("prod-server-1 runs Python 3.10.", "ADD"),
                           ("prod-server-1 was migrated to Python 3.12 today.", "REPLACE")]:
        (claim,) = extract_rules(text, "ops-runbook", now=NOW).claims
        assert engine.ingest(claim, now=NOW).action == expected


# -- LLM path ----------------------------------------------------------------------

LLM_FACTS = {"facts": [
    {"subject": "prod-server-1", "attribute": "python_version", "value": "Python 3.12",
     "context": None, "effective_date": "2026-03-01", "depends_on": []},
    {"subject": "billing-api", "attribute": "python_wheel_target", "value": "3.12",
     "context": "production", "effective_date": None,
     "depends_on": [{"subject": "prod-server-1", "attribute": "python_version"}]},
]}


def test_llm_path_builds_claims(fake_llm):
    fake_llm.when("Text:", LLM_FACTS)
    res = extract("some text", "ops-runbook", now=NOW, llm=fake_llm)
    assert res.mode == "llm" and res.fallback_reason is None
    a, b = res.claims
    assert (a.subject, a.attribute, a.value, a.effective_date, a.source) == \
        ("prod-server-1", "python_version", "Python 3.12", "2026-03-01", "ops-runbook")
    assert b.context == "production"
    assert b.depends_on == ({"subject": "prod-server-1", "attribute": "python_version"},)
    assert a.raw_text == "some text"


def test_llm_prompt_carries_text_now_and_known_vocabulary(fake_llm):
    fake_llm.when("Text:", {"facts": []})
    extract("Zeta runs Python 3.1", "src", now=NOW, llm=fake_llm,
            known_subjects=["prod-server-1", "billing-api"], known_attributes=["python_version", "os"])
    (prompt,) = fake_llm.prompts
    for needle in ("Zeta runs Python 3.1", NOW, "prod-server-1", "billing-api", "python_version", "os"):
        assert needle in prompt


def test_llm_empty_facts_is_an_answer_not_a_failure(fake_llm):
    fake_llm.when("Text:", {"facts": []})
    res = extract("prod-server-1 runs Python 3.10.", "src", now=NOW, llm=fake_llm)
    assert res.mode == "llm" and res.claims == ()      # we trust the model: no rule fallback


def test_llm_numeric_values_become_strings(fake_llm):
    fake_llm.when("Text:", {"facts": [{"subject": "s", "attribute": "a", "value": 3.12}]})
    (c,) = extract("x", "src", now=NOW, llm=fake_llm).claims
    assert c.value == "3.12"


def test_llm_unavailable_degrades_to_rules(fake_llm):   # unscripted FakeLLM raises LLMUnavailable
    res = extract("prod-server-1 runs Python 3.10.", "src", now=NOW, llm=fake_llm)
    assert res.mode == "rules" and "unavailable" in res.fallback_reason.lower()
    assert key(res.claims[0]) == ("prod-server-1", "python_version", "3.10", "global")


def test_llm_error_degrades_to_rules():
    class Broken(LLM):
        def __init__(self):
            super().__init__("replay", cache_path="/nonexistent/c.json")

        def call_json(self, prompt):
            raise LLMError("malformed JSON")

    res = extract("prod-server-1 runs Python 3.10.", "src", now=NOW, llm=Broken())
    assert res.mode == "rules" and "malformed JSON" in res.fallback_reason
    assert len(res.claims) == 1


@pytest.mark.parametrize("payload", [
    {}, {"facts": "nope"}, {"facts": {"a": 1}}, {"facts": None}, {"facts": ["str"]},
    {"facts": [{"subject": "s"}]},                                                 # all entries invalid
    {"facts": [{"subject": "s", "attribute": "a", "value": "v", "effective_date": "soon"}]},
])
def test_llm_unusable_payload_degrades_to_rules(fake_llm, payload):
    fake_llm.when("Text:", payload)
    res = extract("prod-server-1 runs Python 3.10.", "src", now=NOW, llm=fake_llm)
    assert res.mode == "rules" and res.fallback_reason
    assert len(res.claims) == 1


def test_llm_partially_valid_payload_keeps_the_good_facts(fake_llm):
    fake_llm.when("Text:", {"facts": [
        {"subject": "s", "attribute": "a", "value": "v"},
        {"subject": "", "attribute": "a", "value": "v"},
    ]})
    res = extract("x", "src", now=NOW, llm=fake_llm)
    assert res.mode == "llm" and len(res.claims) == 1
    assert len(res.skipped) == 1


def test_provider_none_never_calls_a_model_and_is_not_a_fallback():
    class Spy(LLM):
        called = False

        def call_json(self, prompt):
            Spy.called = True
            raise AssertionError("must not be called")

    res = extract("prod-server-1 runs Python 3.10.", "src", now=NOW, llm=Spy("none"))
    assert res.mode == "rules" and res.fallback_reason is None and not Spy.called
    assert len(extract("prod-server-1 runs Python 3.10.", "src", now=NOW).claims) == 1   # llm=None


def test_demo_never_calls_extraction():
    """The scripted demo is pre-structured: it must not need an LLM or the extractor."""
    import inspect
    from memorymesh import demo
    assert "extractor" not in inspect.getsource(demo)
