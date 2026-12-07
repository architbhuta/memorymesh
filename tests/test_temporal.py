import pytest

from memorymesh import temporal as T
from memorymesh.models import Fact
from memorymesh.store import Store

SLOT = ("prod-server-1", "python_version", "global")


def F(id, vf, vt=None, status="ACTIVE", value="3.10"):
    return Fact(id=id, subject=SLOT[0], attribute=SLOT[1], context=SLOT[2], value=value,
                value_norm=value, raw_text="", valid_from=vf, valid_to=vt, status=status,
                confidence=0.9, stale_reason=None, observed_at=vf)


@pytest.fixture
def store():
    """The demo's final python_version timeline: 3.10 -> 3.11 -> 3.12, plus a disputed 3.8."""
    s = Store()
    for value, vf, vt, status in [("3.10", "2025-11-01", "2026-01-15", "HISTORICAL"),
                                  ("3.12", "2026-03-01", None, "ACTIVE"),
                                  ("3.11", "2026-01-15", "2026-03-01", "HISTORICAL"),
                                  ("3.8", "2026-04-20", None, "DISPUTED")]:
        s.add_fact(subject=SLOT[0], attribute=SLOT[1], context=SLOT[2], value=value,
                   value_norm=value, valid_from=vf, valid_to=vt, status=status,
                   confidence=0.9, observed_at=vf)
    yield s
    s.close()


def values(facts):
    return [f.value_norm for f in facts]


# -- dates ----------------------------------------------------------------------

def test_check_date_accepts_iso_and_rejects_everything_else():
    assert T.check_date("2026-01-20") == "2026-01-20"
    for bad in ["2026-1-20", "2026-13-01", "2026-02-30", "20260120", "", None, "2026-01-20T00:00"]:
        with pytest.raises(ValueError):
            T.check_date(bad)


def test_ranges_are_half_open_and_roll_over():
    assert T.month_range(2026, 1) == ("2026-01-01", "2026-02-01")
    assert T.month_range(2025, 12) == ("2025-12-01", "2026-01-01")
    assert T.year_range(2025) == ("2025-01-01", "2026-01-01")
    assert T.day_range("2026-02-28") == ("2026-02-28", "2026-03-01")
    assert T.next_day("2024-02-28") == "2024-02-29"


# -- predicates -----------------------------------------------------------------

def test_covers_is_half_open():
    f = F(1, "2026-01-15", "2026-03-01")
    assert T.covers(f, "2026-01-15") and T.covers(f, "2026-02-28")
    assert not T.covers(f, "2026-03-01") and not T.covers(f, "2026-01-14")
    assert T.covers(F(2, "2026-03-01"), "2099-01-01")          # open-ended


def test_overlaps_is_half_open_and_ignores_empty_intervals():
    f = F(1, "2025-11-01", "2026-01-15")
    assert T.overlaps(f, "2026-01-01", "2026-02-01")
    assert not T.overlaps(f, "2026-01-15", "2026-02-01")       # ends exactly at start
    assert not T.overlaps(f, "2025-10-01", "2025-11-01")       # starts exactly at end
    assert T.overlaps(F(2, "2026-03-01"), "2027-01-01", "2027-02-01")
    empty = F(3, "2026-01-10", "2026-01-10")
    assert not T.overlaps(empty, "2026-01-01", "2026-02-01") and not T.covers(empty, "2026-01-10")


def test_covering_and_successor_skip_disputed():
    facts = [F(1, "2025-11-01", "2026-03-01", "HISTORICAL"), F(2, "2026-03-01"),
             F(3, "2026-04-20", status="DISPUTED")]
    assert T.covering(facts, "2026-01-15").id == 1
    assert T.covering(facts, "2026-03-01").id == 2
    assert T.covering(facts, "2026-05-01").id == 2              # not the disputed one
    assert T.covering(facts, "2025-01-01") is None
    assert T.successor(facts, "2026-01-15").id == 2
    assert T.successor(facts, "2026-03-01") is None             # strictly after
    assert T.successor(facts, "2025-01-01").id == 1
    assert T.successor(facts, "2026-04-01") is None             # disputed is not a successor


# -- store queries --------------------------------------------------------------

def test_timeline_orders_by_valid_from_and_can_drop_disputed(store):
    assert values(T.timeline(store, *SLOT)) == ["3.10", "3.11", "3.12", "3.8"]
    assert values(T.timeline(store, *SLOT, include_disputed=False)) == ["3.10", "3.11", "3.12"]


@pytest.mark.parametrize("date,expected", [
    ("2025-10-31", []), ("2025-11-01", ["3.10"]), ("2025-12-01", ["3.10"]),
    ("2026-01-14", ["3.10"]), ("2026-01-15", ["3.11"]), ("2026-01-20", ["3.11"]),
    ("2026-03-01", ["3.12"]), ("2026-05-15", ["3.12"]),       # never the disputed 3.8
])
def test_as_of(store, date, expected):
    assert values(T.as_of(store, *SLOT, date)) == expected


@pytest.mark.parametrize("rng,expected", [
    (T.month_range(2025, 12), ["3.10"]),
    (T.month_range(2026, 1), ["3.10", "3.11"]),
    (T.month_range(2026, 3), ["3.12"]),
    (T.month_range(2026, 2), ["3.11"]),
    (T.year_range(2026), ["3.10", "3.11", "3.12"]),
    (T.month_range(2026, 5), ["3.12"]),                        # disputed 3.8 excluded
])
def test_during(store, rng, expected):
    assert values(T.during(store, *SLOT, *rng)) == expected


def test_queries_validate_dates(store):
    with pytest.raises(ValueError):
        T.as_of(store, *SLOT, "Jan 2026")
    with pytest.raises(ValueError):
        T.during(store, *SLOT, "2026-01-01", "2026-2-1")
