"""The Graph tab's DOT string (PLAN.md §9)."""
import re
import shutil
import subprocess

import pytest

from memorymesh import demo
from memorymesh.engine import Claim, Engine
from memorymesh.graph import to_dot
from memorymesh.store import Store


@pytest.fixture(scope="module")
def dr():
    return demo.run()


def node_line(dot, fid):
    (line,) = [l for l in dot.splitlines() if re.match(rf"\s*f{fid} \[", l)]
    return line


def edges(dot):
    return re.findall(r"^\s*f(\d+) -> f(\d+) \[label=\"([^\"]*)\"", dot, re.M)


def test_one_node_per_fact_coloured_by_status(dr):
    dot = to_dot(dr.store)
    assert dot.startswith("digraph") and dot.rstrip().endswith("}")
    assert len(re.findall(r"^\s*f\d+ \[", dot, re.M)) == 13
    assert "#d4edda" in node_line(dot, dr.fact_of["r09"])           # active: green
    assert "#e2e3e5" in node_line(dot, dr.fact_of["r01"])           # historical: grey
    assert "#f8d7da" in node_line(dot, dr.fact_of["r15"])           # disputed: red


def test_nodes_say_what_the_fact_is(dr):
    line = node_line(to_dot(dr.store), dr.fact_of["r09"])
    for text in ("prod-server-1", "python_version", "Python 3.12", "ACTIVE", "2026-03-01"):
        assert text in line


def test_stale_facts_are_marked(dr):
    dot = to_dot(dr.store)
    r03 = node_line(dot, dr.fact_of["r03"])
    assert "stale" in r03 and "#ffc107" in r03                       # amber outline
    assert "stale" not in node_line(dot, dr.fact_of["r09"])


def test_every_link_is_an_edge_from_the_new_fact_to_the_old_one(dr):
    got = {(int(a), int(b), t) for a, b, t in edges(to_dot(dr.store))}
    for link in dr.data["final_links"]:
        assert (dr.fact_of[link["from"]], dr.fact_of[link["to"]], link["type"]) in got


def test_dependency_is_an_edge_to_the_current_value_it_assumed_about(dr):
    dot = to_dot(dr.store)
    (dep,) = [e for e in edges(dot) if e[2].startswith("DEPENDS_ON")]
    assert (int(dep[0]), int(dep[1])) == (dr.fact_of["r03"], dr.fact_of["r09"])
    assert "assumed 3.10" in dep[2]
    assert len(edges(dot)) == 6 + 1


def test_edges_use_distinct_styles_per_type(dr):
    dot = to_dot(dr.store)
    assert re.search(r'label="CONTRADICTS"[^\]]*color="#dc3545"', dot)
    assert re.search(r'label="DEPENDS_ON[^"]*"[^\]]*style="dashed"', dot)


def test_subject_filter_keeps_that_subject_and_what_it_connects_to(dr):
    dot = to_dot(dr.store, subject="billing-api")
    ids = {int(i) for i in re.findall(r"^\s*f(\d+) \[", dot, re.M)}
    billing = {f.id for f in dr.store.all_facts() if f.subject == "billing-api"}
    assert billing <= ids and dr.fact_of["r09"] in ids              # the python fact it depends on
    assert dr.fact_of["r06"] not in ids                              # team chat: unrelated
    assert all(int(a) in ids and int(b) in ids for a, b, _ in edges(dot))   # no dangling edges


def test_special_characters_are_escaped_and_never_break_a_label():
    store = Store()
    store.add_source("doc", "document")
    Engine(store).ingest(Claim("svc", "motto", 'say "hi"\\now\nline two', "doc"), now="2026-01-01")
    dot = to_dot(store)
    assert '\\"hi\\"' in dot and "\\\\now" in dot and "\\nline two" in dot
    for line in dot.splitlines():                   # every line has balanced, unescaped quotes
        assert re.sub(r"\\.", "", line).count('"') % 2 == 0, line
    assert not any(l.lstrip().startswith("line two") for l in dot.splitlines())   # no raw newline leaks


def test_empty_store_is_a_valid_empty_graph():
    dot = to_dot(Store())
    assert dot.startswith("digraph") and not re.search(r"^\s*f\d+ \[", dot, re.M)


def test_output_is_deterministic(dr):
    assert to_dot(dr.store) == to_dot(dr.store)


@pytest.mark.skipif(shutil.which("dot") is None, reason="graphviz is not installed")
def test_graphviz_accepts_the_output(dr):
    p = subprocess.run(["dot", "-Tsvg"], input=to_dot(dr.store), capture_output=True, text=True)
    assert p.returncode == 0 and "<svg" in p.stdout, p.stderr


def _slot_store(*facts):
    store = Store()
    ids = [store.add_fact(subject="web-1", attribute="python_version", value=v, value_norm=v,
                          valid_from=vf, valid_to=vt, status=st, confidence=0.9, observed_at=vf)
           for v, vf, vt, st in facts]
    dep = store.add_fact(subject="api", attribute="wheel", value="3.10", value_norm="3.10",
                         valid_from="2026-01-01", status="ACTIVE", confidence=0.9, observed_at="2026-01-01")
    store.add_dependency(dep, "web-1", "python_version", "global", "3.10")
    return store, ids, dep


def test_dependency_points_at_the_active_fact_even_if_a_later_one_exists():
    store, (active, later), dep = _slot_store(("3.12", "2026-01-01", None, "ACTIVE"),
                                              ("3.11", "2026-02-01", "2026-02-02", "HISTORICAL"))
    (e,) = [e for e in edges(to_dot(store)) if e[2].startswith("DEPENDS_ON")]
    assert (int(e[0]), int(e[1])) == (dep, active)


def test_dependency_without_an_active_fact_points_at_the_latest_undisputed_one():
    store, (old, newer, disputed), dep = _slot_store(
        ("3.9", "2026-01-01", "2026-02-01", "HISTORICAL"), ("3.10", "2026-02-01", "2026-03-01", "HISTORICAL"),
        ("3.8", "2026-04-01", None, "DISPUTED"))
    (e,) = [e for e in edges(to_dot(store)) if e[2].startswith("DEPENDS_ON")]
    assert (int(e[0]), int(e[1])) == (dep, newer)


def test_dependency_on_a_slot_with_only_disputed_facts_draws_no_edge():
    store, _, _ = _slot_store(("3.8", "2026-04-01", None, "DISPUTED"))
    assert not [e for e in edges(to_dot(store)) if e[2].startswith("DEPENDS_ON")]
