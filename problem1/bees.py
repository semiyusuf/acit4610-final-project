"""The Bees Algorithm (Pham et al. 2006), shared by Part A (TSP) and Part B.

Follows the basic BA from Lecture 6 ("Clever Algorithms"), slides
"Flowchart of the Basic BA" and "Pseudocode: Standard BA":

  1. Initialise ns scout bees at random and evaluate them.
  2. Repeat until the evaluation budget is used:
     a. Rank the sites; select the nb best sites; the top ne are elite sites.
     b. Recruitment (waggle dance): nre followers for each elite site,
        nrb (<= nre) followers for each of the other nb - ne best sites.
     c. Local search: each follower is one neighbourhood move from its site.
        The fittest bee of each site (scout or follower) is retained.
     d. Global search: the remaining ns - nb bees become fresh random scouts.
     e. New population = nb retained sites + (ns - nb) fresh scouts.

The problem-specific parts (random solution, neighbourhood move, objective)
are passed in, so the same code runs the swap TSP, the reversal TSP and the
continuous functions. We minimise, so "fitter" means a lower objective value.

Optional (stlim): site abandonment from the "Standard BA" in the lecture,
marked "Not in Original BA Version". It is off by default (stlim=None), so
the default is the basic BA of Pham et al. (2006) required by the brief.
"""
import time
from dataclasses import asdict, dataclass

import numpy as np

BUDGET = 30_000
LOG_EVERY = 100


@dataclass
class BASettings:
    ns: int = 50      # number of scout bees
    nb: int = 10      # number of best sites selected for neighbourhood search
    ne: int = 3       # number of elite sites (ne <= nb)
    nre: int = 30     # recruited bees per elite site
    nrb: int = 10     # recruited bees per other best site (nrb <= nre)
    stlim: int = None  # site abandonment after stlim stagnation cycles (None = off)

    def __post_init__(self):
        assert 0 < self.ne <= self.nb <= self.ns, "need 0 < ne <= nb <= ns"
        assert 0 < self.nrb <= self.nre, "need 0 < nrb <= nre"

    def evaluations_per_cycle(self):
        return self.ne * self.nre + (self.nb - self.ne) * self.nrb + (self.ns - self.nb)


class BudgetExhausted(Exception):
    """Raised when the evaluation budget is used up (an incomplete final cycle is allowed)."""


class Evaluator:
    """Counts every objective evaluation and records the best-so-far history."""

    def __init__(self, objective, budget=BUDGET, log_every=LOG_EVERY):
        self.objective = objective
        self.budget = budget
        self.log_every = log_every
        self.count = 0
        self.best_x, self.best_f = None, np.inf
        self.history = []            # (evaluations, best-so-far objective)

    def __call__(self, x):
        if self.count >= self.budget:
            raise BudgetExhausted
        f = self.objective(x)
        self.count += 1
        if f < self.best_f:
            self.best_f, self.best_x = f, x.copy()
        if self.count % self.log_every == 0 or self.count == self.budget:
            self.history.append((self.count, self.best_f))
        return f


def bees_algorithm(random_solution, neighbour, objective, settings, rng, budget=BUDGET):
    """Run the BA until `budget` evaluations; return a result dictionary.

    random_solution(rng) -> new candidate          (scouting / initialisation)
    neighbour(x, rng)    -> one neighbourhood move  (a recruited bee)
    objective(x)         -> value to minimise
    """
    s = settings
    ev = Evaluator(objective, budget)
    start = time.perf_counter()
    initial_best = np.nan
    cycles = abandoned = 0
    try:
        # 1. Initialise ns scout bees and evaluate where they land.
        sites = []                                  # list of [solution, value, stagnation]
        for _ in range(s.ns):
            x = random_solution(rng)
            sites.append([x, ev(x), 0])
        initial_best = min(site[1] for site in sites)

        while True:
            # 2a. Rank sites (lower objective is better); keep the nb best.
            sites.sort(key=lambda site: site[1])
            best_sites = sites[:s.nb]

            # 2b-c. Recruitment and local search around each best site.
            for rank, site in enumerate(best_sites):
                n_recruits = s.nre if rank < s.ne else s.nrb      # elite sites get more bees
                best_x, best_f = site[0], site[1]
                for _ in range(n_recruits):
                    y = neighbour(site[0], rng)
                    fy = ev(y)
                    if fy < best_f:                                 # fittest bee of the patch
                        best_x, best_f = y, fy
                if best_f < site[1]:
                    site[0], site[1], site[2] = best_x, best_f, 0   # follower becomes the new scout
                else:
                    site[2] += 1                                    # no improvement this cycle
                    if s.stlim is not None and site[2] >= s.stlim:  # optional site abandonment
                        x = random_solution(rng)
                        site[0], site[1], site[2] = x, ev(x), 0
                        abandoned += 1

            # 2d. Global search: the remaining ns - nb bees scout at random.
            scouts = []
            for _ in range(s.ns - s.nb):
                x = random_solution(rng)
                scouts.append([x, ev(x), 0])

            # 2e. New population for the next cycle.
            sites = best_sites + scouts
            cycles += 1
    except BudgetExhausted:
        pass                                        # stop exactly at the budget

    return {
        "best_x": ev.best_x,
        "best_f": ev.best_f,
        "initial_best": initial_best,
        "evaluations": ev.count,
        "runtime_s": time.perf_counter() - start,
        "history": ev.history,
        "cycles_completed": cycles,
        "sites_abandoned": abandoned,
        "settings": asdict(s),
    }
