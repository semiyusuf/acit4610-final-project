"""The three Evolution Strategy variants for portfolio optimisation.

All variants share:
  * the same repair (repair.py), applied to every candidate before it is scored;
  * an Evaluator that counts every objective evaluation (initialisation and
    rejected children included), stops at the budget, and keeps the archive:
    the best feasible allocation seen so far;
  * the same 30,000-evaluation budget.

Variant 1: (1+1)-ES with the 1/5th success rule.
Variants 2 and 3: (mu+lambda)-ES and (mu,lambda)-ES with intermediate weight
recombination, geometric step-size recombination and self-adaptive
per-coordinate step sizes.
"""
import time

import numpy as np

from data_loader import variance
from repair import is_feasible, repair

BUDGET = 30_000
SIGMA_MIN, SIGMA_MAX = 1e-8, 1.0
LOG_EVERY = 100            # record the archive-best variance every 100 evaluations


class BudgetExhausted(Exception):
    """Raised when a candidate would exceed the evaluation budget."""


class Evaluator:
    """Scores candidates, counts evaluations and keeps the archive (best feasible)."""

    def __init__(self, case, budget=BUDGET, log_every=LOG_EVERY):
        self.case = case
        self.budget = budget
        self.log_every = log_every
        self.count = 0
        self.best_w = None
        self.best_v = np.inf
        self.history = []          # (evaluations, archive-best variance)
        self.diag = {}             # diagnostics for the report (final step size, success rate)

    @property
    def remaining(self):
        return self.budget - self.count

    def repair(self, z):
        c = self.case
        return repair(z, c.r, c.R_min, c.j_max)

    def evaluate(self, w):
        """Variance of an already repaired portfolio w; updates the archive."""
        if self.count >= self.budget:
            raise BudgetExhausted
        v = variance(w, self.case.Sigma)
        self.count += 1
        if v < self.best_v and is_feasible(w, self.case.r, self.case.R_min):
            self.best_v, self.best_w = v, w.copy()
        if self.count % self.log_every == 0 or self.count == self.budget:
            self.history.append((self.count, self.best_v))
        return v


def clamp(sigma):
    return np.clip(sigma, SIGMA_MIN, SIGMA_MAX)


def random_start(ev, rng):
    """Uniform values in [0, 1] for every weight, then repair."""
    return ev.repair(rng.uniform(0.0, 1.0, ev.case.n))


# --------------------------------------------------------------------------- (1+1)-ES
def one_plus_one(ev, rng):
    """(1+1)-ES: one parent, one child per step, scalar step size.

    1/5th success rule: sigma *= exp(1/3) after a success (child strictly
    better), sigma *= exp(-1/12) otherwise. Both factors cancel out when
    1 in 5 children succeed: (1/5)(1/3) = (4/5)(1/12).
    """
    n = ev.case.n
    parent = random_start(ev, rng)
    parent_v = ev.evaluate(parent)
    sigma = clamp(0.1 / np.sqrt(n))
    successes = trials = 0
    while ev.remaining > 0:
        child = ev.repair(parent + sigma * rng.standard_normal(n))
        child_v = ev.evaluate(child)
        trials += 1
        if child_v < parent_v:                      # strictly lower variance
            successes += 1
            parent, parent_v = child, child_v
            sigma = clamp(sigma * np.exp(1 / 3))
        else:
            sigma = clamp(sigma * np.exp(-1 / 12))
    ev.diag = {"final_sigma": float(sigma), "success_rate": successes / max(trials, 1)}


# --------------------------------------------------------------------------- population ES
def population_es(ev, rng, plus, mu=10, lam=70):
    """(mu+lambda)-ES if plus is True, otherwise (mu,lambda)-ES.

    Each individual is (weights w, step-size vector sigma, variance v).
    """
    n = ev.case.n
    tau_prime = 1 / np.sqrt(2 * n)                  # shared (global) learning rate
    tau = 1 / np.sqrt(2 * np.sqrt(n))               # per-coordinate learning rate

    # Initialisation: mu random parents, each with step sizes 0.1/sqrt(n).
    parents = []
    for _ in range(mu):
        w = random_start(ev, rng)
        parents.append((w, clamp(np.full(n, 0.1 / np.sqrt(n))), ev.evaluate(w)))

    generations = worsened = 0
    while ev.remaining > 0:
        n_children = min(lam, ev.remaining)         # last batch may be smaller than lambda
        children = []
        for _ in range(n_children):
            a, b = rng.choice(mu, size=2, replace=False)    # two different parents
            (w1, s1, _), (w2, s2, _) = parents[a], parents[b]
            w_rec = (w1 + w2) / 2                           # intermediate recombination
            s_rec = np.sqrt(s1 * s2)                        # geometric mean of step sizes
            z0 = rng.standard_normal()                      # shared by the whole child
            s_new = clamp(s_rec * np.exp(tau_prime * z0 + tau * rng.standard_normal(n)))
            w = ev.repair(w_rec + s_new * rng.standard_normal(n))
            children.append((w, s_new, ev.evaluate(w)))

        pool = parents + children if plus else children
        pool.sort(key=lambda ind: ind[2])                   # lowest variance first
        previous_best = min(p[2] for p in parents)
        parents = pool[:mu]
        generations += 1
        if parents[0][2] > previous_best:                  # population best got worse
            worsened += 1

    best_parent_sigma = parents[0][1]
    ev.diag = {"final_sigma": float(np.mean(best_parent_sigma)), "success_rate": np.nan,
               "generations": generations, "pop_best_worsened": worsened}


def plus_es(ev, rng):
    population_es(ev, rng, plus=True)


def comma_es(ev, rng):
    population_es(ev, rng, plus=False)


VARIANTS = {
    "(1+1)-ES": one_plus_one,
    "(mu+lambda)-ES": plus_es,
    "(mu,lambda)-ES": comma_es,
}


def run(case, variant, seed, budget=BUDGET):
    """One independent run. Returns the archive-best result and the history."""
    rng = np.random.default_rng(seed)
    ev = Evaluator(case, budget)
    start = time.perf_counter()
    VARIANTS[variant](ev, rng)
    runtime = time.perf_counter() - start
    w = ev.best_w
    feasible = w is not None and is_feasible(w, case.r, case.R_min)
    return {
        "case": case.name,
        "variant": variant,
        "seed": seed,
        "n_assets": case.n,
        "R_min": case.R_min,
        "evaluations": ev.count,
        "feasible": feasible,
        "variance": ev.best_v if feasible else np.nan,
        "expected_return": float(case.r @ w) if feasible else np.nan,
        "runtime_s": runtime,
        "final_sigma": ev.diag.get("final_sigma", np.nan),
        "success_rate": ev.diag.get("success_rate", np.nan),
        "generations": ev.diag.get("generations", np.nan),
        "pop_best_worsened": ev.diag.get("pop_best_worsened", np.nan),
        "weights": w,
        "history": ev.history,
    }
