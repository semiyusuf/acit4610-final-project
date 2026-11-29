"""Return targets and the 15 test cases.

For each dataset:
    u_i     = 1/n                  (equal allocation)
    R_eq    = r^T u
    r_max   = max_i r_i
    R_min(alpha) = (1 - alpha) * R_eq + alpha * r_max,  alpha in {0.25, 0.50, 0.75}
"""
from dataclasses import dataclass

import numpy as np

from data_loader import DATASETS, load_portfolio

ALPHAS = [0.25, 0.50, 0.75]


@dataclass
class Case:
    """Everything an ES run needs for one test case."""
    name: str          # e.g. "port1_alpha050"
    dataset: str       # e.g. "port1"
    alpha: float
    r: np.ndarray
    Sigma: np.ndarray
    R_min: float
    r_max: float
    j_max: int         # index of the asset with the highest mean return

    @property
    def n(self):
        return len(self.r)


def case_name(dataset, alpha):
    return f"{dataset}_alpha{int(round(alpha * 100)):03d}"


def return_target(r, alpha):
    """R_min(alpha) for mean-return vector r."""
    n = len(r)
    u = np.ones(n) / n
    R_eq = r @ u
    return (1 - alpha) * R_eq + alpha * r.max()


def make_case(dataset, alpha):
    r, _, _, Sigma = load_portfolio(dataset)
    return Case(
        name=case_name(dataset, alpha),
        dataset=dataset,
        alpha=alpha,
        r=r,
        Sigma=Sigma,
        R_min=float(return_target(r, alpha)),
        r_max=float(r.max()),
        j_max=int(np.argmax(r)),
    )


def all_cases():
    """The 15 assignment test cases, port1_alpha025 ... port5_alpha075."""
    return [make_case(d, a) for d in DATASETS for a in ALPHAS]
