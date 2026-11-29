"""Checks for Part A: data loading, targets and repair.

Run from the repository root:   python problem2/validate.py
Writes problem2/results/targets.csv (the 15 test cases and their targets).
"""
from pathlib import Path

import numpy as np
import pandas as pd

from data_loader import DATASETS, load_portfolio, variance
from repair import is_feasible, project_simplex, repair
from targets import all_cases, return_target

RESULTS = Path(__file__).resolve().parent / "results"


def check_port1():
    """Parser validation checkpoint from the brief."""
    r, _, _, Sigma = load_portfolio("port1")
    u = np.ones(len(r)) / len(r)
    R_eq, V_u, R_min = r @ u, variance(u, Sigma), return_target(r, 0.50)
    print(f"port1  R_eq  = {R_eq:.15f}   (brief: 0.003504064516129)")
    print(f"port1  V(u)  = {V_u:.15f}   (brief: 0.001130937943724)")
    print(f"port1  R_min = {R_min:.15f}   (brief: 0.007184532258065)")
    assert abs(R_eq - 0.003504064516129) < 1e-12
    assert abs(V_u - 0.001130937943724) < 1e-12
    assert abs(R_min - 0.007184532258065) < 1e-12


def check_brief_example():
    """The 3-asset example from the brief: A has V = 0.0097, B has V = 0.0081."""
    s = np.array([0.1, 0.2, 0.3])
    Sigma = np.diag(s ** 2)                  # zero correlations
    r = np.array([0.02, 0.06, 0.10])
    for name, w, R_exp, V_exp in [("A", [0.5, 0.3, 0.2], 0.048, 0.0097),
                                  ("B", [0.6, 0.3, 0.1], 0.040, 0.0081)]:
        w = np.array(w)
        assert abs(r @ w - R_exp) < 1e-12 and abs(variance(w, Sigma) - V_exp) < 1e-12
    print("brief example: A (R=4.8%, V=0.0097) and B (R=4.0%, V=0.0081) reproduced")


def check_repair():
    """Small hand-checkable cases for the two repair steps."""
    # Simplex projection: (0.7, -0.2, 0.6) -> theta = 0.15 -> (0.55, 0, 0.45)
    q = project_simplex([0.7, -0.2, 0.6])
    assert np.allclose(q, [0.55, 0.0, 0.45])
    # A vector already on the simplex is unchanged
    assert np.allclose(project_simplex([0.2, 0.3, 0.5]), [0.2, 0.3, 0.5])
    # Return repair: r = (0.02, 0.06, 0.10), q = (1, 0, 0) has R = 0.02 < 0.04
    r = np.array([0.02, 0.06, 0.10])
    w = repair(np.array([1.0, 0.0, 0.0]), r, 0.04, j_max=2)
    assert np.allclose(w, [0.75, 0.0, 0.25]) and abs(r @ w - 0.04) < 1e-15
    # Random vectors on every case: repaired portfolios are always feasible
    rng = np.random.default_rng(0)
    for case in all_cases():
        for _ in range(200):
            z = rng.normal(0, 1, case.n) * rng.choice([0.01, 1, 100])
            assert is_feasible(repair(z, case.r, case.R_min, case.j_max), case.r, case.R_min)
    print("repair: hand examples correct; 3,000 random repairs all feasible")


def targets_table():
    rows = []
    for case in all_cases():
        n = case.n
        u = np.ones(n) / n
        rows.append({"case": case.name, "dataset": case.dataset, "n_assets": n, "alpha": case.alpha,
                     "R_eq": case.r @ u, "r_max": case.r_max, "R_min": case.R_min,
                     "V_equal_weights": variance(u, case.Sigma)})
    df = pd.DataFrame(rows)
    RESULTS.mkdir(exist_ok=True)
    df.to_csv(RESULTS / "targets.csv", index=False)
    print(df.to_string(index=False, float_format=lambda x: f"{x:.6f}"))


if __name__ == "__main__":
    for d in DATASETS:
        r, *_ = load_portfolio(d)            # also asserts n and record counts
    print("all 5 datasets loaded: asset and correlation-record counts match the brief")
    check_port1()
    check_brief_example()
    check_repair()
    targets_table()
