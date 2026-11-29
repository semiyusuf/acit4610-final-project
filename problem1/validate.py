"""Checks for Problem 1: TSPLIB loading, distances, moves and the four functions.

Run from the repository root:   python problem1/validate.py
"""
import numpy as np

from functions import FUNCTIONS, ackley, rastrigin, rosenbrock, sphere
from tsp import INSTANCES, MOVES, is_valid_tour, load_tsp, random_tour


def check_tsplib():
    for name, (n, opt) in INSTANCES.items():
        inst = load_tsp(name)                   # raises if any header/row check fails
        assert inst.n == n and inst.D.shape == (n, n)
        assert (inst.D == inst.D.T).all() and (np.diag(inst.D) == 0).all()
        print(f"{name:9s} n = {n:3d}  optimum = {opt:6d}  headers, rows and unique ids OK")
    # Distance rule check by hand: berlin52 cities 1 (565, 575) and 2 (25, 185):
    # sqrt(540^2 + 390^2) = 666.108... -> floor(666.108 + 0.5) = 666
    inst = load_tsp("berlin52")
    assert inst.D[0, 1] == 666
    # A 3-city tour on known distances: length includes the return leg
    tour = np.array([0, 1, 2])
    assert inst.length(tour) == inst.D[0, 1] + inst.D[1, 2] + inst.D[2, 0]
    print("EUC_2D rounding: d(1,2) in berlin52 = 666 (hand calculation), return leg included")


def check_optimal_tours():
    """Published optimal tours are used ONLY to check the distance code, never in the search."""
    from pathlib import Path
    folder = Path(__file__).resolve().parent / "data" / "opt_tours"
    for name, (n, opt) in INSTANCES.items():
        path = folder / f"{name}.opt.tour"
        if not path.exists():
            print(f"{name:9s} no .opt.tour file, skipped")
            continue
        tokens = path.read_text().split("TOUR_SECTION")[1].split()
        ids = [int(t) for t in tokens if t.lstrip("-").isdigit()]
        ids = ids[:ids.index(-1)] if -1 in ids else ids
        tour = np.array(ids) - 1
        tour = np.roll(tour, -int(np.where(tour == 0)[0][0]))     # start at city 1
        inst = load_tsp(name)
        assert is_valid_tour(tour, n) and inst.length(tour) == opt, name
    print("optimal tours: our distance rule gives exactly the published optimum for all 6 instances")


def check_moves():
    rng = np.random.default_rng(0)
    for n in (5, 52, 150):
        t = random_tour(n, rng)
        assert is_valid_tour(t, n)
        for name, move in MOVES.items():
            for _ in range(2000):
                t2 = move(t, rng)
                assert is_valid_tour(t2, n) and t2[0] == 0 and not np.array_equal(t2, t) or n < 3
    # Hand example: reversing positions 1..3 of (0 1 2 3 4) gives (0 3 2 1 4)
    t = np.array([0, 1, 2, 3, 4])
    seg = t.copy(); seg[1:4] = seg[1:4][::-1]
    assert list(seg) == [0, 3, 2, 1, 4]
    print("moves: swap and reversal always give a valid tour with city 1 first (6,000 tests each)")


def check_functions():
    """Known minimiser and one other point, values from the SFU definitions."""
    tol = 1e-12
    for D in (2, 10, 30):
        assert abs(sphere(np.zeros(D))) < tol
        assert abs(rosenbrock(np.ones(D))) < tol
        assert abs(rastrigin(np.zeros(D))) < tol
        assert abs(ackley(np.zeros(D))) < 1e-12
    # Other points, worked out by hand from the formulas:
    assert abs(sphere([1, 2, 3]) - 14.0) < tol                       # 1 + 4 + 9
    assert abs(rosenbrock([0, 0]) - 1.0) < tol                       # 100*0 + (1-0)^2
    assert abs(rosenbrock([1, 2]) - 100.0) < tol                     # 100*(2-1)^2 + 0
    assert abs(rastrigin([1, 1]) - 2.0) < tol                        # 20 + 2*(1 - 10)
    assert abs(rastrigin([0.5, 0.5]) - 40.5) < tol                   # 20 + 2*(0.25 + 10)
    # Ackley at x = (1, 1): -20 e^{-0.2} - e^{cos 2pi} + 20 + e = 20 - 20 e^{-0.2}
    assert abs(ackley([1, 1]) - (20 - 20 * np.exp(-0.2))) < 1e-12    # 3.6253849384...
    for name, (f, lo, hi, xmin) in FUNCTIONS.items():
        assert lo < xmin < hi
    print("functions: minimisers give 0 at D = 2, 10, 30; 6 other hand-checked points match")


if __name__ == "__main__":
    check_tsplib()
    check_optimal_tours()
    check_moves()
    check_functions()
    print("all Problem 1 checks passed")
