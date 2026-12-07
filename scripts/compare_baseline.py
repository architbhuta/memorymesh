"""Compare MemoryMesh with the naive baseline on the demo questions.

    python scripts/compare_baseline.py              # side-by-side table and accuracy
    python scripts/compare_baseline.py --sweep      # also show the baseline for k = 1..5
    python scripts/compare_baseline.py --full       # do not truncate answers
    python scripts/compare_baseline.py --check      # exit 1 unless MemoryMesh >= 11/12 and beats the baseline

Both systems ingest the same records in the same order and are graded by the same scorer.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from baseline import compare  # noqa: E402
from memorymesh import demo  # noqa: E402


def _k(value: str) -> int:
    k = int(value)
    if k < 1:
        raise argparse.ArgumentTypeError(f"k must be at least 1, got {k}")
    return k


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--k", type=_k, default=3, help="sentences the baseline retrieves (default 3)")
    ap.add_argument("--sweep", action="store_true", help="also report the baseline for k = 1..5")
    ap.add_argument("--full", action="store_true", help="do not truncate answers")
    ap.add_argument("--check", action="store_true",
                    help=f"exit 1 unless MemoryMesh scores >= {compare.CHECK_MIN}/12 and beats the baseline")
    ap.add_argument("--data", default=str(demo.DEMO_FACTS), help="demo facts JSON")
    ap.add_argument("--questions", default=str(compare.QUESTIONS), help="demo questions JSON")
    args = ap.parse_args(argv)

    data, questions = demo.load(args.data), compare.load_questions(args.questions)
    result = compare.run_comparison(args.k, data=data, questions=questions)
    print(compare.format_table(result, full=args.full))

    if args.sweep:
        print("\nBaseline accuracy by retrieval depth:")
        for k, n in compare.sweep(range(1, 6), data=data, questions=questions).items():
            print(f"  k={k}  {n}/{result.total}")

    if not args.check:
        return 0
    mm, base, total = result.memorymesh_correct, result.baseline_correct, result.total
    print()
    if mm >= compare.CHECK_MIN and base < mm:
        print(f"CHECK PASSED: MemoryMesh {mm}/{total} beats the baseline {base}/{total}.")
        return 0
    print(f"CHECK FAILED: MemoryMesh {mm}/{total} (needs >= {compare.CHECK_MIN}), "
          f"baseline {base}/{total} (must be lower).")
    return 1


if __name__ == "__main__":
    sys.exit(main())
