"""Spatial matrices for A = -L_BS; time stepping lives in pricing.py."""

import numpy as np
import scipy.sparse as sp

from .grid import bernoulli, coefficients


def _assemble(lower, diag, upper):
    """Leave boundary rows zero: pricing replaces them with Dirichlet rows."""
    for band in (lower, diag, upper):
        band[[0, -1]] = 0.0
    A = sp.diags([lower[1:], diag, upper[:-1]], [-1, 0, 1], format="csr")
    return A, (lower, diag, upper)


def build_spatial_operator(S, r, q, sigma):
    """Exponential-fitted approximation of -L_BS on a uniform grid.

    Interior coefficients have nonpositive off-diagonals and row sum r.
    For r >= 0 the Dirichlet time-step matrix I + c*A is an M-matrix.
    Returns the CSR matrix and its (lower, diagonal, upper) coefficient arrays.
    """
    a, _, pe = coefficients(S, r, q, sigma)
    h = S[1] - S[0]
    bp, bm = bernoulli(pe), bernoulli(-pe)
    lower = -a * bp / h**2
    upper = -a * bm / h**2
    diag = -(lower + upper) + r
    return _assemble(lower, diag, upper)


def build_central_spatial_operator(S, r, q, sigma):
    """Central-difference control; an off-diagonal turns positive if |Pe| > 2."""
    a, b, _ = coefficients(S, r, q, sigma)
    h = S[1] - S[0]
    lower = -a / h**2 + b / (2.0 * h)
    upper = -a / h**2 - b / (2.0 * h)
    diag = 2.0 * a / h**2 + r
    return _assemble(lower, diag, upper)


def apply_dirichlet(M, F, left, right):
    """Return copies with identity boundary rows and prescribed boundary values."""
    matrix = M.tolil(copy=True)
    matrix[0, :] = 0.0
    matrix[0, 0] = 1.0
    matrix[-1, :] = 0.0
    matrix[-1, -1] = 1.0
    rhs = np.array(F, dtype=float, copy=True)
    rhs[0], rhs[-1] = left, right
    return matrix.tocsr(), rhs
