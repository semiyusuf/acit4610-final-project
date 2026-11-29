"""Load the OR-Library portfolio files and build the covariance matrix.

File format (https://people.brunel.ac.uk/~mastjjb/jeb/orlib/portinfo.html):
    line 1          : number of assets n
    next n lines    : mean return r_i and standard deviation s_i of asset i
    remaining lines : i  j  C_ij   (asset indices start at 1)

The covariance matrix is Sigma_ij = s_i * s_j * C_ij.
"""
from pathlib import Path

import numpy as np

DATA_DIR = Path(__file__).resolve().parent / "data" / "orlib"
DATASETS = ["port1", "port2", "port3", "port4", "port5"]

# Number of assets and correlation records stated in the assignment brief.
EXPECTED = {
    "port1": (31, 496),
    "port2": (85, 3655),
    "port3": (89, 4005),
    "port4": (98, 4851),
    "port5": (225, 25425),
}


def load_portfolio(name, data_dir=DATA_DIR):
    """Return (r, s, C, Sigma) for a dataset such as 'port1'.

    r     : mean return of each asset, shape (n,)
    s     : standard deviation of each asset, shape (n,)
    C     : symmetric correlation matrix, shape (n, n)
    Sigma : covariance matrix, shape (n, n)
    """
    tokens = (Path(data_dir) / f"{name}.txt").read_text().split()

    n = int(tokens[0])

    # The next 2n numbers are (mean, std) pairs, one pair per asset.
    pairs = np.array(tokens[1:1 + 2 * n], dtype=float)
    r = pairs[0::2]
    s = pairs[1::2]

    # The rest are (i, j, correlation) triples. Each pair is listed once,
    # so we store the value in both C[i, j] and C[j, i].
    triples = np.array(tokens[1 + 2 * n:], dtype=float).reshape(-1, 3)
    i = triples[:, 0].astype(int) - 1      # file counts from 1, Python from 0
    j = triples[:, 1].astype(int) - 1
    C = np.zeros((n, n))
    C[i, j] = triples[:, 2]
    C[j, i] = triples[:, 2]

    if name in EXPECTED:
        exp_n, exp_records = EXPECTED[name]
        assert n == exp_n, f"{name}: expected {exp_n} assets, got {n}"
        assert len(triples) == exp_records, f"{name}: expected {exp_records} records, got {len(triples)}"
    assert np.allclose(np.diag(C), 1.0), f"{name}: diagonal correlations must be 1"

    Sigma = np.outer(s, s) * C             # Sigma[i, j] = s[i] * s[j] * C[i, j]
    return r, s, C, Sigma


def expected_return(w, r):
    """R(w) = r^T w."""
    return float(r @ w)


def variance(w, Sigma):
    """V(w) = w^T Sigma w (the objective we minimise)."""
    return float(w @ Sigma @ w)
