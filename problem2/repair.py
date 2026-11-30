import numpy as np

TOL = 1e-8


def project_simplex(z):
    """Closest point to z (in Euclidean distance) with q >= 0 and sum(q) = 1."""
    z = np.asarray(z, dtype=float)
    u = np.sort(z)[::-1]                    # values from largest to smallest
    css = np.cumsum(u) - 1.0                # running sum minus the target sum 1
    k = np.arange(1, len(z) + 1)
    # rho = the number of entries that stay positive after subtracting theta
    rho = np.nonzero(u - css / k > 0)[0][-1]
    theta = css[rho] / (rho + 1)
    return np.maximum(z - theta, 0.0)


def repair(z, r, R_min, j_max):
    """Return a feasible portfolio built from the raw vector z."""
    q = project_simplex(z)
    R_q = r @ q
    if R_q >= R_min:
        return q
    r_max = r[j_max]
    beta = (R_min - R_q) / (r_max - R_q)    # 0 < beta <= 1, since R_q < R_min <= r_max
    w = (1.0 - beta) * q
    w[j_max] += beta                        # + beta * e_j
    return w


def is_feasible(w, r, R_min, tol=TOL):
    """Feasibility check with the tolerances required by the brief."""
    return bool(
        np.all(w >= -tol)
        and abs(w.sum() - 1.0) <= tol
        and r @ w >= R_min - tol
    )
