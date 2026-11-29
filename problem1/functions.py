"""Benchmark functions for Problem 1, Part B (Surjanovic & Bingham, SFU library).

All four are unshifted and noiseless, with global minimum f = 0.
"""
import numpy as np


def sphere(x):
    """f(x) = sum x_i^2.  Minimum f(0) = 0."""
    x = np.asarray(x, dtype=float)
    return float(np.sum(x ** 2))


def rosenbrock(x):
    """f(x) = sum_{i=1}^{D-1} [100 (x_{i+1} - x_i^2)^2 + (1 - x_i)^2].  Minimum f(1) = 0."""
    x = np.asarray(x, dtype=float)
    return float(np.sum(100.0 * (x[1:] - x[:-1] ** 2) ** 2 + (1.0 - x[:-1]) ** 2))


def rastrigin(x):
    """f(x) = 10 D + sum [x_i^2 - 10 cos(2 pi x_i)].  Minimum f(0) = 0."""
    x = np.asarray(x, dtype=float)
    return float(10.0 * len(x) + np.sum(x ** 2 - 10.0 * np.cos(2 * np.pi * x)))


def ackley(x, a=20.0, b=0.2, c=2 * np.pi):
    """f(x) = -a exp(-b sqrt(mean x_i^2)) - exp(mean cos(c x_i)) + a + e.  Minimum f(0) = 0."""
    x = np.asarray(x, dtype=float)
    return float(-a * np.exp(-b * np.sqrt(np.mean(x ** 2)))
                 - np.exp(np.mean(np.cos(c * x))) + a + np.e)


# name -> (function, lower bound, upper bound, known minimiser value)
FUNCTIONS = {
    "sphere": (sphere, -5.12, 5.12, 0.0),
    "rosenbrock": (rosenbrock, -5.0, 10.0, 1.0),
    "rastrigin": (rastrigin, -5.12, 5.12, 0.0),
    "ackley": (ackley, -32.768, 32.768, 0.0),
}
