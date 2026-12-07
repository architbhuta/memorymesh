import pytest

import test_dataset as ref      # reference implementation lives with the dataset checks
from memorymesh import normalize as n


# -- agreement with the reference on every demo record -------------------------

def test_matches_reference_on_all_demo_records(demo_facts):
    for r in demo_facts["records"]:
        f = r["fact"]
        attr = n.norm_attribute(f["attribute"])
        assert attr == ref.norm_attribute(f["attribute"]), r["id"]
        assert n.norm_value(f["value"], attr) == ref.norm_value(f["value"], attr), r["id"]
        assert [n.norm_subject(f["subject"]), attr, n.norm_context(f["context"])] == ref.slot_of(r), r["id"]


# -- attributes ----------------------------------------------------------------

@pytest.mark.parametrize("raw,expected", [
    ("python_version", "python_version"),
    ("Python Version", "python_version"),
    ("py version", "python_version"),
    ("PY-VERSION", "python_version"),
    ("python", "python_version"),
    ("db", "database"),
    ("DB Engine", "database"),
    ("operating system", "os"),
    ("messaging", "chat_tools"),
    ("some brand new attribute", "some_brand_new_attribute"),   # unknown: keyed, not dropped
])
def test_norm_attribute(raw, expected):
    assert n.norm_attribute(raw) == expected


def test_norm_attribute_custom_registry():
    reg = {"colour": {"cardinality": "single", "value_type": "text", "aliases": ["color"]}}
    assert n.norm_attribute("Color", reg) == "colour"
    assert n.norm_attribute("python", reg) == "python"


# -- subjects and contexts -----------------------------------------------------

@pytest.mark.parametrize("raw,expected", [
    ("prod-server-1", "prod-server-1"),
    ("  Prod Server 1 ", "prod-server-1"),
    ("prod_server_1", "prod-server-1"),
    ("Billing-API", "billing-api"),
])
def test_norm_subject(raw, expected):
    assert n.norm_subject(raw) == expected


def test_norm_subject_alias_map():
    assert n.norm_subject("Prod", {"prod": "prod-server-1"}) == "prod-server-1"


@pytest.mark.parametrize("raw,expected", [
    (None, "global"), ("", "global"), ("   ", "global"),
    ("Production", "production"), (" Project X ", "project-x"),
])
def test_norm_context(raw, expected):
    assert n.norm_context(raw) == expected


# -- values --------------------------------------------------------------------

@pytest.mark.parametrize("raw,expected", [
    ("Python 3.10", "3.10"),
    ("python 3.8", "3.8"),
    ("3.12", "3.12"),
    ("3.12.0", "3.12"),
    ("python=3.12.0", "3.12"),
    ("3.10.0", "3.10"),
    ("3.0", "3.0"),            # two-part versions keep their .0
    ("3.0.0", "3.0"),
    ("3.12.4", "3.12.4"),
    ("  Python   3.11 ", "3.11"),
])
def test_norm_value_versions(raw, expected):
    assert n.norm_value(raw, "python_version") == expected


def test_norm_value_version_without_digits_is_kept():
    assert n.norm_value("Latest", "python_version") == "latest"


@pytest.mark.parametrize("raw,expected", [
    ("Postgres 15.4 with pgvector", "postgres 15.4 with pgvector"),   # never reduced to "15.4"
    ("Ubuntu  24.04", "ubuntu 24.04"),
    ("Slack", "slack"),
])
def test_norm_value_text_is_not_reduced(raw, expected):
    attr = "database" if "ostgres" in raw else "os" if "buntu" in raw else "chat_tools"
    assert n.norm_value(raw, attr) == expected


def test_unknown_attribute_defaults_to_single_text():
    assert n.cardinality("nonexistent") == "single"
    assert n.value_type("nonexistent") == "text"
    assert n.norm_value("Foo 1.2.0", "nonexistent") == "foo 1.2.0"


def test_cardinality_from_registry():
    assert n.cardinality("chat_tools") == "multi"
    assert n.cardinality("python_version") == "single"


# -- refinement (R4) -----------------------------------------------------------

@pytest.mark.parametrize("new,old,expected", [
    ("postgres 15.4 with pgvector", "postgres", True),       # r08
    ("ubuntu 24.04", "ubuntu 22.04", False),                 # r10: replace, not modify
    ("postgres 15.4", "sqlite", False),                      # r17
    ("postgres", "postgres 15.4", False),                    # less specific is not a refinement
    ("postgres", "postgres", False),                         # equal: duplicate, not refinement
    ("3.12", "3.11", False),
    ("anything", "", False),
])
def test_is_refinement(new, old, expected):
    assert n.is_refinement(new, old) is expected


def test_refinement_on_demo_records(demo_facts):
    recs = {r["id"]: r for r in demo_facts["records"]}

    def v(rid):
        f = recs[rid]["fact"]
        return n.norm_value(f["value"], n.norm_attribute(f["attribute"]))

    assert n.is_refinement(v("r08"), v("r04"))
    assert not n.is_refinement(v("r10"), v("r02"))
    assert not n.is_refinement(v("r17"), v("r05"))
    assert not n.is_refinement(v("r09"), v("r01"))


# -- fuzzy attribute matching (§6.2) ------------------------------------------

def test_match_attribute_exact_and_near_and_gray_and_new():
    known = ["python_version", "database"]
    assert n.match_attribute("python_version", known) == ("same", "python_version")
    assert n.match_attribute("python_versions", known) == ("same", "python_version")   # ratio ~0.97
    kind, name = n.match_attribute("python_ver_num", known)
    assert (kind, name) == ("gray", "python_version")
    assert n.match_attribute("favourite_colour", known) == ("new", None)
    assert n.match_attribute("anything", []) == ("new", None)
