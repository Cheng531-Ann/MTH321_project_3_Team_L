"""American/European put pricing: spatial matrix -> time steps -> solves.

A approximates -L_BS. A theta step solves min(M V-F, V-g)=0 with
M=I+theta*dt*A and F=(I-(1-theta)*dt*A)V_old. CN uses theta=1/2;
its first n_rannacher full steps use backward Euler (theta=1).
"""

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from .free_boundary import extract_free_boundary
from .grid import make_grid
from .operators import apply_dirichlet, build_central_spatial_operator, build_spatial_operator
from .solvers import policy_iteration, psor


def _problem(market, Smax, N, n_steps, operator):
    if not isinstance(n_steps, (int, np.integer)) or n_steps < 1:
        raise ValueError("n_steps must be a positive integer")
    if Smax <= max(market.K, market.S0):
        raise ValueError("Smax must exceed both K and S0")
    builders = {"fitted": build_spatial_operator, "central": build_central_spatial_operator}
    if operator not in builders:
        raise ValueError(f"unknown spatial operator {operator!r}")
    S, _ = make_grid(Smax, N)
    A, _ = builders[operator](S, market.r, market.q, market.sigma)
    payoff = np.maximum(market.K - S, 0.0)
    return S, A, payoff, market.T / n_steps


def _march(S, A, payoff, dt, n_steps, scheme, n_rannacher, solve_stage,
           left_boundary, monitor):
    """Shared time integrator; each stage returns (value, iterations, residual)."""
    if scheme not in ("BE", "CN", "TRBDF2"):
        raise ValueError(f"unknown time scheme {scheme!r}")
    if not isinstance(n_rannacher, (int, np.integer)) or n_rannacher < 0:
        raise ValueError("n_rannacher must be a nonnegative integer")
    if not isinstance(monitor, (bool, np.bool_)):
        raise ValueError("monitor must be True or False")
    identity = sp.eye(len(S), format="csr")
    matrices = {}

    def stage(weight, rhs, guess, tau):
        # Constant market and dt: assemble each distinct step matrix once.
        if weight not in matrices:
            matrices[weight], _ = apply_dirichlet(
                identity + weight * dt * A, np.zeros(len(S)), 0.0, 0.0
            )
        rhs[0], rhs[-1] = left_boundary(tau), 0.0
        return solve_stage(matrices[weight], rhs, guess)

    V = payoff.copy()
    history, total_iters, last_residual = [], 0, 0.0
    for step in range(n_steps):
        tau = (step + 1) * dt
        if scheme == "TRBDF2":
            # Trapezoidal half-step, then BDF2 over the full time level.
            Vstar, it1, res1 = stage(0.25, V - 0.25 * dt * (A @ V), V,
                                     (step + 0.5) * dt)
            V, it2, res2 = stage(1.0 / 3.0, (4.0 * Vstar - V) / 3.0, Vstar, tau)
            iterations, last_residual = it1 + it2, max(res1, res2)
        else:
            theta = 1.0 if scheme == "BE" or step < n_rannacher else 0.5
            rhs = V - (1.0 - theta) * dt * (A @ V)
            V, iterations, last_residual = stage(theta, rhs, V, tau)
        total_iters += iterations
        if monitor:
            boundary, lo, hi = extract_free_boundary(S, V, payoff)
            history.append({"tau": tau, "B": boundary, "bracket": (lo, hi),
                            "residual": last_residual, "policy_iters": iterations})
    return V, history, total_iters, last_residual


def _lcp_stage(solver, payoff, tol, maxit, omega):
    if solver == "policy":
        limit = 200 if maxit is None else maxit
        return lambda M, F, guess: policy_iteration(M, F, payoff, guess, tol=tol, maxit=limit)
    if solver == "psor":
        limit = 20000 if maxit is None else maxit
        return lambda M, F, guess: psor(M, F, payoff, guess, omega=omega, tol=tol,
                                       max_sweeps=limit)
    raise ValueError(f"unknown LCP solver {solver!r}")


def solve_lcp(market, Smax, N, n_steps, scheme="CN", n_rannacher=2,
              solver="policy", tol=1e-10, maxit=None, omega=1.2,
              monitor=True, operator="fitted"):
    """Price the American put with BE or CN and policy iteration or PSOR.

    V>=g is enforced at every time level. CN uses two full BE startup steps
    by default; set n_rannacher=0 for the no-startup negative control.
    Return (V, S, history, total_iterations, final_stage_residual).
    history includes per-level residuals and exercise-boundary grid brackets.
    For TR-BDF2 use solve_trbdf2(). Nonconvergence raises RuntimeError.
    """
    if scheme not in ("BE", "CN"):
        raise ValueError("solve_lcp supports 'BE' and 'CN'; use solve_trbdf2 for TR-BDF2")
    S, A, payoff, dt = _problem(market, Smax, N, n_steps, operator)
    stage = _lcp_stage(solver, payoff, tol, maxit, omega)
    V, history, iterations, residual = _march(
        S, A, payoff, dt, n_steps, scheme, n_rannacher, stage,
        lambda tau: market.K, monitor,
    )
    return V, S, history, iterations, residual


def solve_trbdf2(market, Smax, N, n_steps, solver="policy", tol=1e-10,
                  maxit=None, omega=1.2, monitor=True):
    """Two constrained stages per step; second-order/L-stable on smooth linear ODEs.

    Returns the same tuple as solve_lcp. No BE startup is applied. Linear
    L-stability alone does not guarantee monotonicity of the obstacle solution.
    """
    S, A, payoff, dt = _problem(market, Smax, N, n_steps, "fitted")
    stage = _lcp_stage(solver, payoff, tol, maxit, omega)
    V, history, iterations, residual = _march(
        S, A, payoff, dt, n_steps, "TRBDF2", 0, stage, lambda tau: market.K, monitor,
    )
    return V, S, history, iterations, residual


def solve_european_linear(market, Smax, N, n_steps, scheme="CN",
                          n_rannacher=2, operator="fitted"):
    """Remove the obstacle and use V(0,tau)=K exp(-r*tau) for verification."""
    S, A, payoff, dt = _problem(market, Smax, N, n_steps, operator)
    factorizations = {}

    def stage(M, F, guess):
        key = id(M)
        if key not in factorizations:
            factorizations[key] = spla.factorized(M.tocsc())
        V = factorizations[key](F)
        return V, 1, float(np.linalg.norm(M @ V - F, np.inf))

    V, _, _, _ = _march(
        S, A, payoff, dt, n_steps, scheme, n_rannacher, stage,
        lambda tau: market.K * np.exp(-market.r * tau), False,
    )
    return V, S


def solve_penalty(market, Smax, N, n_steps, scheme="CN", n_rannacher=2,
                  penalty=1e6, tol=1e-10, maxit=50):
    """Lagged penalty solve of V_tau - L_BS V - penalty*(g-V)_+ = 0.

    BE/CN stepping and startup match solve_lcp exactly. At each stage,
    (M+dt*P)V=F+dt*P*g, with P=penalty on rows below the obstacle.
    Check the penalized residual relative to max(1,||F||inf); failure raises.
    Returns (V, S, final_max_obstacle_violation, total_linear_solves).
    """
    if scheme not in ("BE", "CN"):
        raise ValueError("penalty supports 'BE' and 'CN'")
    if not np.isfinite(penalty) or penalty <= 0 or tol <= 0 or maxit < 1:
        raise ValueError("penalty, tol and maxit must be positive")
    S, A, payoff, dt = _problem(market, Smax, N, n_steps, "fitted")

    def stage(M, F, guess):
        guess = guess.copy()
        scale = max(1.0, float(np.linalg.norm(F, np.inf)))
        for iteration in range(1, maxit + 1):
            coefficient = dt * penalty * (guess < payoff)
            coefficient[[0, -1]] = 0.0
            penalized = M + sp.diags(coefficient, format="csr")
            V = spla.spsolve(penalized.tocsc(), F + coefficient * payoff)
            equation = M @ V - F - dt * penalty * np.maximum(payoff - V, 0.0)
            residual = float(np.linalg.norm(equation, np.inf)) / scale
            if np.isfinite(residual) and residual <= tol:
                return V, iteration, residual
            guess = V
        raise RuntimeError(f"penalty iteration failed after {maxit} solves: residual={residual:.3e}")

    V, _, iterations, _ = _march(
        S, A, payoff, dt, n_steps, scheme, n_rannacher, stage,
        lambda tau: market.K, False,
    )
    violation = float(np.max(np.maximum(payoff - V, 0.0)))
    return V, S, violation, iterations
