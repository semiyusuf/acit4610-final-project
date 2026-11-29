"""TSPLIB loading, distances, tour length and tour validation (Problem 1, Part A).

Representation (Lecture 1, "How does a GA solve the TSP?"): the path
representation, a permutation of city identifiers. City 1 is fixed as the
first city; the return leg to city 1 is part of the length but is not stored
as a second entry in the permutation.
"""
from pathlib import Path

import numpy as np

DATA_DIR = Path(__file__).resolve().parent / "data" / "tsplib"

# Instances, sizes and optimal tour lengths from the brief / TSPLIB.
INSTANCES = {
    "eil51": (51, 426),
    "berlin52": (52, 7542),
    "st70": (70, 675),
    "eil76": (76, 538),
    "kroA100": (100, 21282),
    "ch150": (150, 6528),
}

REQUIRED_HEADERS = ["NAME", "TYPE", "DIMENSION", "EDGE_WEIGHT_TYPE"]


class TSPInstance:
    """One TSPLIB instance with its coordinates and rounded distance matrix."""

    def __init__(self, name, ids, coords, optimum=None):
        self.name = name
        self.ids = ids                      # city identifiers from the file (1..n)
        self.coords = coords                # shape (n, 2)
        self.optimum = optimum
        self.n = len(ids)
        self.D = euc2d_matrix(coords)

    def length(self, tour):
        """L(pi) = sum of consecutive legs + the return leg, each leg rounded."""
        return int(self.D[tour, np.roll(tour, -1)].sum())


def euc2d_matrix(coords):
    """TSPLIB EUC_2D: d_ij = floor(sqrt((a_i - a_j)^2 + (b_i - b_j)^2) + 0.5)."""
    diff = coords[:, None, :] - coords[None, :, :]
    return np.floor(np.sqrt((diff ** 2).sum(axis=2)) + 0.5).astype(np.int64)


def load_tsp(name, data_dir=DATA_DIR):
    """Parse and validate a TSPLIB .tsp file."""
    lines = (Path(data_dir) / f"{name}.tsp").read_text().splitlines()

    headers, i = {}, 0
    while i < len(lines) and not lines[i].strip().startswith("NODE_COORD_SECTION"):
        if ":" in lines[i]:
            key, value = lines[i].split(":", 1)
            headers[key.strip()] = value.strip()
        i += 1

    # --- header validation required by the brief
    missing = [h for h in REQUIRED_HEADERS if h not in headers]
    if missing:
        raise ValueError(f"{name}: missing headers {missing}")
    if i == len(lines):
        raise ValueError(f"{name}: no NODE_COORD_SECTION")
    if headers["NAME"] != name:
        raise ValueError(f"{name}: NAME is {headers['NAME']!r}")
    if headers["TYPE"] != "TSP":
        raise ValueError(f"{name}: TYPE must be TSP, got {headers['TYPE']!r}")
    if headers["EDGE_WEIGHT_TYPE"] != "EUC_2D":
        raise ValueError(f"{name}: EDGE_WEIGHT_TYPE must be EUC_2D")
    n = int(headers["DIMENSION"])

    # --- coordinate rows
    rows = []
    for line in lines[i + 1:]:
        line = line.strip()
        if not line or line == "EOF":
            break
        city, x, y = line.split()[:3]
        rows.append((int(city), float(x), float(y)))
    if len(rows) != n:
        raise ValueError(f"{name}: DIMENSION is {n} but {len(rows)} coordinate rows were found")
    ids = np.array([r[0] for r in rows])
    if len(set(ids.tolist())) != n:
        raise ValueError(f"{name}: city identifiers are not unique")
    if sorted(ids.tolist()) != list(range(1, n + 1)):
        raise ValueError(f"{name}: city identifiers must be 1..{n}")
    if name in INSTANCES and INSTANCES[name][0] != n:
        raise ValueError(f"{name}: expected {INSTANCES[name][0]} cities, file has {n}")

    order = np.argsort(ids)                 # store cities in identifier order 1..n
    coords = np.array([[r[1], r[2]] for r in rows])[order]
    optimum = INSTANCES.get(name, (None, None))[1]
    return TSPInstance(name, ids[order], coords, optimum)


def is_valid_tour(tour, n):
    """Every city (index 0..n-1) exactly once, with city 1 (index 0) first."""
    tour = np.asarray(tour)
    return len(tour) == n and tour[0] == 0 and np.array_equal(np.sort(tour), np.arange(n))


def gap_percent(length, optimum):
    """Gap(%) = 100 * (L_BA - L*) / L*."""
    return 100.0 * (length - optimum) / optimum


def random_tour(n, rng):
    """Uniformly shuffled permutation with city 1 (index 0) fixed in front."""
    return np.concatenate(([0], rng.permutation(np.arange(1, n))))


# --- neighbourhood moves (Lecture 1: "reciprocal exchange" and "inversion")
def swap_move(tour, rng):
    """Swap the cities at two random positions (never position 0, city 1)."""
    i, j = rng.choice(np.arange(1, len(tour)), size=2, replace=False)
    new = tour.copy()
    new[i], new[j] = new[j], new[i]
    return new


def reversal_move(tour, rng):
    """Reverse the segment between two random positions (never position 0)."""
    i, j = np.sort(rng.choice(np.arange(1, len(tour)), size=2, replace=False))
    new = tour.copy()
    new[i:j + 1] = new[i:j + 1][::-1]
    return new


MOVES = {"swap": swap_move, "reversal": reversal_move}
