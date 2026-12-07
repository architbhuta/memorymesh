"""The shared question scorer (PLAN.md §6.8): the same one grades MemoryMesh and the baseline."""
import pytest

from memorymesh.scoring import contains, score


@pytest.mark.parametrize("text, needle, hit", [
    ("3.10", "3.10", True),
    ("3.10", "3.1", False),            # a prefix of a version is not that version
    ("3.12", "3.1", False),
    ("python 3.8 now", "3.8", True),
    ("Python 3.12.", "3.12", True),    # sentence-final period
    ("Python 3.12.0", "3.12", False),  # a longer version is another version
    ("v3.12", "3.12", False),          # glued to a letter
    ("slack-random said", "slack-random", True),
    ("The Slack, Discord", "slack", True),
    ("SLACK", "slack", True),          # case-insensitive
    ("pgvector", "gvector", False),
    ("postgres 15.4 with pgvector", "postgres 15.4", True),
    ("", "x", False),
])
def test_contains(text, needle, hit):
    assert contains(text, needle) is hit


def test_correct_needs_every_expected_and_no_forbidden():
    assert score("Python 3.10, Python 3.11", ["3.10", "3.11"], ["3.12"]).correct
    assert not score("Python 3.10", ["3.10", "3.11"], ["3.12"]).correct           # missing one
    assert not score("Python 3.10, Python 3.12", ["3.10"], ["3.12"]).correct      # forbidden present


def test_score_reports_what_went_wrong():
    s = score("Python 3.10 and 3.12", ["3.10", "3.11"], ["3.12", "3.8"])
    assert s.missing == ("3.11",) and s.forbidden_found == ("3.12",) and not s.correct


def test_empty_expectations():
    assert score("anything", [], []).correct
    assert not score("", ["x"], []).correct
