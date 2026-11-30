"""Solvers for min(M V - F, V - g) = 0, with checked convergence."""

import numpy as np
import scipy.sparse.linalg as spla


def complementarity_residual(M, V, F, g):
    """Infinity norm of the componentwise minimum of PDE and obstacle slack."""
    return float(np.linalg.norm(np.minimum(M @ V - F, V - g), np.inf))


def policy_iteration(M, F, g, x0, tol=1e-10, maxit=200):
    """Choose exercise/PDE rows, solve the continuation system, and repeat.

    Exercise rows enforce V=g. Continuation rows enforce M V=F. The smaller
    residual selects the equation at each node. Return (V, solves, residual);
    raise RuntimeError if the full complementarity residual does not converge.
    """
    if tol <= 0 or maxit < 1:
        raise ValueError("tol and maxit must be positive")
    g = np.asarray(g, dtype=float)
    V = np.maximum(np.asarray(x0, dtype=float), g)
    for iteration in range(maxit + 1):
        pde_slack = M @ V - F
        obstacle_slack = V - g
        residual = float(np.linalg.norm(np.minimum(pde_slack, obstacle_slack), np.inf))
        if np.isfinite(residual) and residual <= tol:
            return V, iteration, residual
        if iteration == maxit:
            break

        # Continuation wins ties, so zero-payoff tail nodes are solved together.
        exercise = np.flatnonzero(obstacle_slack < pde_slack)
        continuation = np.flatnonzero(obstacle_slack >= pde_slack)
        V = g.copy()
        if continuation.size:
            reduced = M[continuation][:, continuation].tocsc()
            rhs = F[continuation] - M[continuation][:, exercise] @ g[exercise]
            V[continuation] = spla.spsolve(reduced, rhs)

    raise RuntimeError(f"policy iteration failed after {maxit} solves: residual={residual:.3e}")


def psor(M, F, g, x0, omega=1.2, tol=1e-10, max_sweeps=20000,
         check_every=100):
    """Projected SOR with left-to-right Gauss-Seidel ordering.

    M must be tridiagonal with positive diagonal. Return (V, sweeps, residual)
    only when the full residual meets tol; otherwise raise RuntimeError.
    """
    if not 0.0 < omega < 2.0:
        raise ValueError("omega must lie strictly between 0 and 2")
    if tol <= 0 or max_sweeps < 1 or check_every < 1:
        raise ValueError("tol, max_sweeps and check_every must be positive")
    diagonal = M.diagonal().astype(float)
    lower, upper = M.diagonal(-1), M.diagonal(1)
    if np.any(diagonal <= 0):
        raise ValueError("PSOR requires a positive diagonal")
    V = np.maximum(np.asarray(x0, dtype=float), g).copy()
    for sweep in range(1, max_sweeps + 1):
        for i in range(len(V)):
            row = diagonal[i] * V[i]
            if i:
                row += lower[i - 1] * V[i - 1]
            if i + 1 < len(V):
                row += upper[i] * V[i + 1]
            V[i] = max(g[i], V[i] + omega * (F[i] - row) / diagonal[i])
        if sweep % check_every == 0 or sweep == max_sweeps:
            residual = complementarity_residual(M, V, F, g)
            if np.isfinite(residual) and residual <= tol:
                return V, sweep, residual
    raise RuntimeError(f"PSOR failed after {max_sweeps} sweeps: residual={residual:.3e}")
