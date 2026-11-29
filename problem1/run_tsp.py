"""Problem 1, Part A: run the Bees Algorithm on the six TSPLIB instances.

Full experiment set (6 instances x 2 neighbourhoods x 10 seeds = 120 runs):
    python problem1/run_tsp.py

One instance only, for example:
    python problem1/run_tsp.py --instance berlin52

Outputs (in problem1/results/tsp/):
    runs.csv                    one row per run: initial best, final length, gap, runtime, evaluations, tour
    convergence/<instance>.csv  best-so-far tour length every 100 evaluations, per neighbourhood and seed
"""
import argparse
from pathlib import Path

import pandas as pd

from bees import BUDGET, BASettings, bees_algorithm
from tsp import INSTANCES, MOVES, gap_percent, is_valid_tour, load_tsp, random_tour

import numpy as np

SEEDS = list(range(10))     # the same seeds for both neighbourhood versions
# BA settings (the same for swap and reversal). Chosen on separate tuning seeds 100-102;
# see README. 126 evaluations per cycle -> about 238 cycles within 30,000 evaluations.
TSP_SETTINGS = BASettings(ns=20, nb=4, ne=1, nre=50, nrb=20, stlim=None)
RESULTS = Path(__file__).resolve().parent / "results" / "tsp"


def run_one(inst, move_name, seed, settings=TSP_SETTINGS, budget=BUDGET):
    rng = np.random.default_rng(seed)
    res = bees_algorithm(
        random_solution=lambda r: random_tour(inst.n, r),     # uniformly shuffled, city 1 first
        neighbour=MOVES[move_name],                           # one random swap or reversal
        objective=inst.length,
        settings=settings,
        rng=rng,
        budget=budget,
    )
    tour = res["best_x"]
    assert is_valid_tour(tour, inst.n), "returned tour is not a valid permutation"
    assert inst.length(tour) == res["best_f"]
    return res, tour


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--instance", choices=list(INSTANCES), help="run only this instance")
    parser.add_argument("--neighbourhood", choices=list(MOVES), help="run only this neighbourhood")
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--out", default=str(RESULTS))
    args = parser.parse_args()

    names = [args.instance] if args.instance else list(INSTANCES)
    moves = [args.neighbourhood] if args.neighbourhood else list(MOVES)
    out = Path(args.out)
    (out / "convergence").mkdir(parents=True, exist_ok=True)
    rows, total, done = [], len(names) * len(moves) * len(args.seeds), 0

    for name in names:
        inst = load_tsp(name)
        curves = []
        for move in moves:
            for seed in args.seeds:
                res, tour = run_one(inst, move, seed)
                rows.append({
                    "instance": name, "neighbourhood": move, "seed": seed, "cities": inst.n,
                    "optimum": inst.optimum, "initial_best": res["initial_best"],
                    "final_length": res["best_f"], "gap_percent": gap_percent(res["best_f"], inst.optimum),
                    "runtime_s": res["runtime_s"], "evaluations": res["evaluations"],
                    "cycles_completed": res["cycles_completed"],
                    # tour as city identifiers (1-based), starting at city 1; return leg implied
                    "tour": " ".join(str(c + 1) for c in tour),
                })
                curves += [{"neighbourhood": move, "seed": seed, "evaluations": e, "best_length": v}
                           for e, v in res["history"]]
                done += 1
                print(f"[{done:3d}/{total}] {name:9s} {move:8s} seed {seed}  "
                      f"L = {res['best_f']:6d}  gap = {rows[-1]['gap_percent']:6.2f}%  "
                      f"{res['runtime_s']:.2f}s", flush=True)
        pd.DataFrame(curves).to_csv(out / "convergence" / f"{name}.csv", index=False)

    pd.DataFrame(rows).to_csv(out / "runs.csv", index=False)
    print(f"\nSaved {len(rows)} runs to {out / 'runs.csv'}")


if __name__ == "__main__":
    main()
