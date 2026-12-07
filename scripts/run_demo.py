"""Ingest the scripted demo and print every decision.

    python scripts/run_demo.py              # print decisions
    python scripts/run_demo.py --check      # also compare with data/demo_facts.json; exit 1 on mismatch
    python scripts/run_demo.py --db demo.db # keep the resulting SQLite file

The demo's expected decisions assume no LLM, so the LLM is off unless --use-llm is given.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from memorymesh import demo  # noqa: E402
from memorymesh.store import Store  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="compare with expected decisions and final state")
    ap.add_argument("--db", default=":memory:", help="SQLite path (default: in memory)")
    ap.add_argument("--data", default=str(demo.DEMO_FACTS), help="demo facts JSON")
    ap.add_argument("--use-llm", action="store_true", help="use the LLM configured in the environment")
    ap.add_argument("--quiet", action="store_true", help="do not print reasons")
    args = ap.parse_args(argv)

    llm = None
    if args.use_llm:
        from memorymesh.llm import get_llm
        llm = get_llm()

    store = Store(args.db)
    store.reset()
    dr = demo.run(demo.load(args.data), store=store, llm=llm)
    for rec, out in dr.steps:
        print(demo.describe(dr, rec, out))
        if not args.quiet:
            print(f"    {out.reason}")

    if not args.check:
        return 0
    mismatches = demo.check(dr)
    print()
    if not mismatches:
        print(f"CHECK PASSED: {len(dr.steps)} decisions, {len(dr.data['final_state'])} facts, "
              f"{len(dr.data['final_links'])} links match the spec.")
        return 0
    print(f"CHECK FAILED: {len(mismatches)} mismatch(es)")
    for m in mismatches:
        print(f"  {m}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
