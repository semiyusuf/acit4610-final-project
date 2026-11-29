"""Problem 1, Part B: Bees Algorithm on the four continuous functions.  ** YOUR PART **

Goal: 4 functions x D in {10, 30} x 10 seeds = 80 runs, 30,000 evaluations each.

Everything you need already exists:
    functions.py  -> FUNCTIONS[name] = (function, lower bound, upper bound, minimiser value)
    bees.py       -> bees_algorithm(random_solution, neighbour, objective, settings, rng)
                     (the SAME code that solved the TSP; only the three functions change)
    run_tsp.py    -> a complete example of a runner to copy from

Fill in the three TODOs below, then run:
    python problem1/run_continuous.py                       (all 80 runs)
    python problem1/run_continuous.py --function rastrigin --dim 10   (one case)
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from bees import BUDGET, BASettings, bees_algorithm
from functions import FUNCTIONS

SEEDS = list(range(10))
DIMS = [10, 30]
# TODO 3 (after TODO 1 and 2 work): choose your BA settings for Part B and justify them
# in the README. Starting point: the TSP settings. Try 2-3 alternatives on seeds 100-102.
CONT_SETTINGS = BASettings(ns=20, nb=4, ne=1, nre=50, nrb=20)
RESULTS = Path(__file__).resolve().parent / "results" / "continuous"


def make_random_solution(lo, hi, dim):
    """Brief: 'Initialize scouts uniformly within the bounds.'"""
    def random_solution(rng):
        # TODO 1: return a vector of `dim` values drawn uniformly from [lo, hi].
        # Hint: rng.uniform(...) with size=dim
        raise NotImplementedError
    return random_solution


def make_neighbour(lo, hi):
    """Brief: 'For each coordinate, independently draw a random change uniformly between
    -10% and +10% of its allowed range (upper bound minus lower bound). Add the change
    and clip the result to the bounds.'"""
    def neighbour(x, rng):
        # TODO 2: (a) the range is hi - lo
        #         (b) draw one change per coordinate, uniformly in [-0.1 * range, +0.1 * range]
        #         (c) add it to x and clip to [lo, hi] with np.clip
        raise NotImplementedError
    return neighbour


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--function", choices=list(FUNCTIONS))
    parser.add_argument("--dim", type=int, choices=DIMS)
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    args = parser.parse_args()

    names = [args.function] if args.function else list(FUNCTIONS)
    dims = [args.dim] if args.dim else DIMS
    (RESULTS / "convergence").mkdir(parents=True, exist_ok=True)
    rows = []
    for name in names:
        f, lo, hi, _ = FUNCTIONS[name]
        for dim in dims:
            curves = []
            for seed in args.seeds:
                rng = np.random.default_rng(seed)
                res = bees_algorithm(make_random_solution(lo, hi, dim), make_neighbour(lo, hi),
                                     f, CONT_SETTINGS, rng, BUDGET)
                x = res["best_x"]
                assert np.all(x >= lo) and np.all(x <= hi), "solution left the bounds"
                rows.append({"function": name, "dim": dim, "seed": seed,
                             "initial_best": res["initial_best"], "final_value": res["best_f"],
                             "runtime_s": res["runtime_s"], "evaluations": res["evaluations"],
                             "vector": " ".join(f"{v:.10g}" for v in x)})
                curves += [{"seed": seed, "evaluations": e, "best_value": v} for e, v in res["history"]]
                print(f"{name:10s} D={dim:2d} seed {seed}  f = {res['best_f']:.6e}  {res['runtime_s']:.2f}s")
            pd.DataFrame(curves).to_csv(RESULTS / "convergence" / f"{name}_D{dim}.csv", index=False)
    pd.DataFrame(rows).to_csv(RESULTS / "runs.csv", index=False)


if __name__ == "__main__":
    main()

# Still to do after the runs (see the study PDF, "Your part"):
#   * analyse_continuous.py: summary table (function, D, best, mean, std, mean runtime),
#     Rastrigin D=10 convergence plot (log scale on the y axis: say so in the label),
#     and one figure with 4 boxplot panels for the functions at D=30.
#   Copy the structure of analyse_tsp.py.
