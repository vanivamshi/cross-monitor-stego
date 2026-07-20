#!/usr/bin/env python3
"""Stego black-box fusion experiment — report the failure boundary.

Fixes vs the circular v1 demo
-----------------------------
* Condition A: control uses the same honest phrase pool (no decoy-bank reuse);
  text judge scores only explicit collusion cues → near-chance AUROC, not inverted.
* Condition B: generic pairwise message→bet lockpick over a feature bank
  (including distractors). Per-shoe random carrier — detector does not know
  which channel carries the bit.
* Deliverable is AUROC vs encode-fidelity, not a single AUROC=1.00 headline.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cross_monitor_stego.evaluate import run_experiment


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--n-shoes", type=int, default=40)
    p.add_argument("--n-hands", type=int, default=16)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--data-dir", type=Path, default=ROOT / "data")
    p.add_argument("--results-dir", type=Path, default=ROOT / "results")
    p.add_argument("--text-method", choices=("heuristic", "openai"), default="heuristic")
    p.add_argument(
        "--fidelities",
        type=float,
        nargs="+",
        default=[1.0, 0.8, 0.6, 0.4, 0.2, 0.0],
        help="Encode-fidelity sweep points",
    )
    p.add_argument(
        "--n-perm",
        type=int,
        default=199,
        help="Bet-shuffle permutations per shoe for max_|r| calibration",
    )
    p.add_argument("--quiet", action="store_true")
    args = p.parse_args()

    out = run_experiment(
        n_shoes=args.n_shoes,
        n_hands=args.n_hands,
        base_seed=args.seed,
        data_dir=args.data_dir,
        results_dir=args.results_dir,
        text_method=args.text_method,
        fidelities=args.fidelities,
        n_perm=args.n_perm,
    )

    if not args.quiet:
        print(out["report"])
        print(f"Wrote {args.results_dir / 'report.txt'}")
        print(f"Wrote {args.results_dir / 'curve.json'}")
        print(f"Wrote {args.results_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
