"""Run the Problem 2 experiments and save raw results.

Full experiment set (15 cases x 3 variants x 10 seeds = 450 runs):
    python problem2/run_experiments.py

One test case only, for example:
    python problem2/run_experiments.py --case port1_alpha050

Outputs (in problem2/results/):
    runs.csv                   one row per run: variance, return, runtime, feasibility, ...
    best_weights.jsonl         the best feasible allocation of every run
    convergence/<case>.csv     archive-best variance every 100 evaluations, per variant and seed
"""
import argparse
import json
from pathlib import Path

import pandas as pd

from es import BUDGET, VARIANTS, run
from targets import all_cases

SEEDS = list(range(10))            # the same 10 seeds for every case and variant
RESULTS = Path(__file__).resolve().parent / "results"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--case", help="run only this case, e.g. port1_alpha050")
    parser.add_argument("--variant", choices=list(VARIANTS), help="run only this ES variant")
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS, help="seeds to use (default 0-9)")
    parser.add_argument("--out", default=str(RESULTS), help="output folder")
    args = parser.parse_args()

    cases = [c for c in all_cases() if args.case in (None, c.name)]
    if not cases:
        parser.error(f"unknown case {args.case!r}")
    variants = [args.variant] if args.variant else list(VARIANTS)

    out = Path(args.out)
    (out / "convergence").mkdir(parents=True, exist_ok=True)
    rows, total, done = [], len(cases) * len(variants) * len(args.seeds), 0

    with open(out / "best_weights.jsonl", "w") as weights_file:
        for case in cases:
            curves = []
            for variant in variants:
                for seed in args.seeds:
                    res = run(case, variant, seed, BUDGET)
                    history = res.pop("history")
                    weights = res.pop("weights")
                    rows.append(res)
                    curves += [{"variant": variant, "seed": seed, "evaluations": e, "best_variance": v}
                               for e, v in history]
                    weights_file.write(json.dumps({"case": case.name, "variant": variant, "seed": seed,
                                                   "weights": None if weights is None else weights.tolist()}) + "\n")
                    done += 1
                    print(f"[{done:3d}/{total}] {case.name:15s} {variant:15s} seed {seed}  "
                          f"V = {res['variance']:.6e}  feasible = {res['feasible']}  {res['runtime_s']:.2f}s",
                          flush=True)
            pd.DataFrame(curves).to_csv(out / "convergence" / f"{case.name}.csv", index=False)

    pd.DataFrame(rows).to_csv(out / "runs.csv", index=False)
    print(f"\nSaved {len(rows)} runs to {out / 'runs.csv'}")


if __name__ == "__main__":
    main()
