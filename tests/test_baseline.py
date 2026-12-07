"""The naive baseline: an append-only list of raw sentences, top-k keyword overlap (PLAN.md §6.8)."""
import ast
import inspect

import pytest

from baseline import naive_memory
from baseline.naive_memory import NaiveMemory, tokens


def mem(*pairs, k=3):
    m = NaiveMemory(k=k)
    for text, source in pairs:
        m.add(text, source)
    return m


# -- tokens ------------------------------------------------------------------------

def test_tokens_keep_hostnames_and_versions_whole():
    assert tokens("prod-server-1 runs Python 3.10.") >= {"prod-server-1", "3.10", "python"}
    assert "3.1" not in tokens("Python 3.10") and "prod-server-1" not in tokens("prod-server-10")


def test_tokens_drop_stopwords_possessives_and_plural_s():
    assert tokens("What is the history of prod-server-1's Python version?") == \
        {"history", "prod-server-1", "python", "version"}
    assert tokens("chat tools") == tokens("chat tool")
    assert tokens("Postgres 15.4") == tokens("postgres 15.4") and "15.4" in tokens("Postgres 15.4")


def test_stemming_leaves_short_words_and_double_s_alone():
    assert tokens("OS bus gas") == {"os", "bus", "gas"}          # <= 3 letters: untouched
    assert tokens("access class") == {"access", "class"}         # "-ss" is not a plural


def test_tokens_are_case_insensitive_and_empty_for_only_stopwords():
    assert tokens("PYTHON") == tokens("python")
    assert tokens("What is the") == set()


# -- storage -----------------------------------------------------------------------

def test_add_is_append_only_and_keeps_duplicates_and_sources():
    m = NaiveMemory()
    a = m.add("prod-server-1 runs Python 3.10.", "ops-runbook", "2025-11-01")
    b = m.add("prod-server-1 runs Python 3.10.", "monitoring-agent")
    assert len(m) == 2 and m.entries == [a, b]
    assert (a.text, a.source, a.observed_at) == ("prod-server-1 runs Python 3.10.", "ops-runbook", "2025-11-01")
    assert b.observed_at is None and a != b


def test_from_records_ingests_in_file_order(demo_facts):
    m = NaiveMemory.from_records(demo_facts["records"])
    assert [e.text for e in m.entries] == [r["raw_text"] for r in demo_facts["records"]]
    assert [e.source for e in m.entries] == [r["source"] for r in demo_facts["records"]]
    assert m.entries[0].observed_at == "2025-11-01"


# -- retrieval ---------------------------------------------------------------------

def test_retrieve_returns_only_sentences_that_share_a_keyword():
    m = mem(("prod-server-1 runs Python 3.10.", "a"), ("billing-api uses SQLite.", "b"), ("We use Slack.", "c"))
    assert [e.source for e in m.retrieve("What Python version does prod-server-1 run?")] == ["a"]


def test_retrieve_ranks_by_overlap_then_newest_first():
    m = mem(("alpha beta", "s1"), ("alpha beta gamma", "s2"), ("alpha", "s3"), ("alpha beta", "s4"), k=4)
    assert [e.source for e in m.retrieve("alpha beta gamma")] == ["s2", "s4", "s1", "s3"]


def test_retrieve_is_limited_to_k():
    m = mem(*[(f"python note {i}", f"s{i}") for i in range(6)], k=2)
    assert [e.source for e in m.retrieve("python")] == ["s5", "s4"]
    assert len(m.retrieve("python", k=4)) == 4 and len(m.retrieve("python", k=99)) == 6


def test_version_tokens_do_not_match_by_prefix():
    m = mem(("Python 3.1", "old"), ("Python 3.10", "new"))
    assert [e.source for e in m.retrieve("Which has 3.10?")] == ["new"]


def test_question_with_nothing_to_match_returns_nothing():
    m = mem(("prod-server-1 runs Python 3.10.", "a"))
    assert m.retrieve("What is the") == [] and m.retrieve("zebra") == []
    assert NaiveMemory().retrieve("python") == []


@pytest.mark.parametrize("bad", [0, -1])
def test_k_must_be_positive(bad):
    with pytest.raises(ValueError):
        NaiveMemory(k=bad)
    with pytest.raises(ValueError):
        NaiveMemory().retrieve("python", k=bad)


# -- answers -----------------------------------------------------------------------

def test_answer_joins_retrieved_sentences_with_their_sources():
    m = mem(("prod-server-1 runs Python 3.10.", "ops-runbook"), ("prod-server-1 was migrated to Python 3.12.", "migration-notice"))
    a = m.ask("What Python does prod-server-1 run?")
    # "run" matches "runs", so the older sentence overlaps on 3 tokens against 2 and ranks first
    assert a.answer == ("prod-server-1 runs Python 3.10. [ops-runbook]; "
                        "prod-server-1 was migrated to Python 3.12. [migration-notice]")
    assert [e.source for e in a.entries] == ["ops-runbook", "migration-notice"]
    assert a.values == ("3.10", "3.12")


def test_baseline_has_no_notion_of_time_so_it_returns_the_old_value_too():
    m = mem(("prod-server-1 runs Python 3.10.", "a"), ("prod-server-1 now runs Python 3.12.", "b"))
    a = m.ask("What Python version does prod-server-1 run now?")
    assert "3.10" in a.answer and "3.12" in a.answer


def test_values_are_deduplicated_versions_in_rank_order():
    m = mem(("python 3.12 here", "a"), ("python 3.12 there", "b"), ("python 3.12.0 too", "c"))
    assert m.ask("python").values == ("3.12.0", "3.12")


def test_empty_answer_when_nothing_matches():
    a = NaiveMemory().ask("What Python?")
    assert a.answer == "" and a.entries == () and a.values == ()


def test_ask_is_deterministic():
    m = mem(("alpha beta", "x"), ("alpha beta", "y"), ("beta", "z"))
    assert m.ask("alpha beta") == m.ask("alpha beta")


def test_the_baseline_borrows_nothing_from_memorymesh():
    """Fairness: the comparison point must not share normalization, temporal or scoring code."""
    imported = set()
    for node in ast.walk(ast.parse(inspect.getsource(naive_memory))):
        if isinstance(node, ast.Import):
            imported |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            imported.add((node.module or "").split(".")[0])
    assert "memorymesh" not in imported and "scoring" not in imported
