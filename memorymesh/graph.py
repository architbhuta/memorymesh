"""Facts, links and dependencies as a Graphviz DOT string for `st.graphviz_chart` (PLAN.md §9).

One node per fact, coloured by status (ACTIVE green, HISTORICAL grey, DISPUTED red); a stale fact
gets an amber outline and a "stale" line. One edge per link, drawn from the new fact to the one it
acted on (SUPERSEDES, REFINES, CONTRADICTS, PRECEDES), and one dashed DEPENDS_ON edge from each
dependent fact to the fact currently holding the value it depends on.
"""
from __future__ import annotations

from .models import Fact
from .store import Store

FILL = {"ACTIVE": "#d4edda", "HISTORICAL": "#e2e3e5", "DISPUTED": "#f8d7da"}
EDGE_STYLE = {"SUPERSEDES": 'color="#6c757d"', "REFINES": 'color="#6f42c1"',
              "CONTRADICTS": 'color="#dc3545" style="dashed"', "PRECEDES": 'color="#0d6efd"'}
STALE_OUTLINE = "#ffc107"


def _esc(text: str) -> str:
    return text.replace("\\", "\\\\").replace('"', '\\"').replace("\r", "").replace("\n", "\\n")


def _node(f: Fact) -> str:
    ctx = "" if f.context == "global" else f" [{f.context}]"
    until = "now" if f.valid_to is None else f.valid_to
    lines = [f"#{f.id} {f.subject} {f.attribute}{ctx}", f.value, f"{f.status} {f.valid_from} to {until}"]
    border = 'color="#6c757d"'
    if f.stale_reason:
        lines.append("stale")
        border = f'color="{STALE_OUTLINE}" penwidth=3'
    return f'  f{f.id} [label="{_esc(chr(10).join(lines))}" fillcolor="{FILL[f.status]}" {border}];'


def _dependency_target(store: Store, dep) -> Fact | None:
    """The ACTIVE fact of the slot depended on, else the latest undisputed one."""
    facts = store.slot_facts(dep.dep_subject, dep.dep_attribute, dep.dep_context)
    active = [f for f in facts if f.status == "ACTIVE"]
    pool = active or [f for f in facts if f.status != "DISPUTED"]
    return pool[-1] if pool else None


def to_dot(store: Store, *, subject: str | None = None) -> str:
    facts = {f.id: f for f in store.all_facts()}
    edges = [(l.from_fact, l.to_fact, l.type, EDGE_STYLE[l.type]) for l in store.links()]
    for dep in store.all_dependencies():
        target = _dependency_target(store, dep)
        if target is not None:
            edges.append((dep.fact_id, target.id, f"DEPENDS_ON (assumed {dep.assumed_value or 'unknown'})",
                          'color="#fd7e14" style="dashed"'))
    keep = set(facts)
    if subject is not None:
        keep = {i for i, f in facts.items() if f.subject == subject}
        keep |= {b for a, b, _, _ in edges if a in keep} | {a for a, b, _, _ in edges if b in keep}
    out = ["digraph memorymesh {", "  rankdir=LR;",
           '  node [shape=box style="rounded,filled" fontname="Helvetica" fontsize=10];',
           '  edge [fontname="Helvetica" fontsize=9];']
    out += [_node(facts[i]) for i in sorted(keep)]
    out += [f'  f{a} -> f{b} [label="{_esc(label)}" {style}];'
            for a, b, label, style in edges if a in keep and b in keep]
    out.append("}")
    return "\n".join(out)
