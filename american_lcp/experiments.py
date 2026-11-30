"""Verification and numerical-design experiments in report order.

Results contain current computations and explicit reference descriptions. Arrays
stay in memory for plotting; scalar rows can be written directly to CSV.
"""

from __future__ import annotations

from dataclasses import asdict, replace
import time

import numpy as np

from .benchmarks import binomial_american_put, european_put
from .free_boundary import extract_free_boundary
from .grid import coefficients, make_grid
from .operators import build_central_spatial_operator, build_spatial_operator
from .pricing import solve_european_linear, solve_lcp, solve_penalty, solve_trbdf2


def value_at(S, V, S0):
    return float(np.interp(S0, S, V))


def _smooth_region_error(S, V, Sref, Vref, lo, hi, npts=257):
    """Maximum interpolation error on the shared part of [lo, hi]."""
    lo, hi = max(lo, S[0], Sref[0]), min(hi, S[-1], Sref[-1])
    if lo >= hi:
        raise ValueError("the requested smooth region does not overlap the grids")
    grid = np.linspace(lo, hi, npts)
    return float(np.max(np.abs(np.interp(grid, S, V) - np.interp(grid, Sref, Vref))))


def make_reference(market, Smax=400.0, N=3200, n_steps=4000):
    """Compute a fresh fitted CN+Rannacher LCP reference."""
    V, S, *_ = solve_lcp(
        market, Smax=float(Smax), N=int(N), n_steps=int(n_steps),
        scheme="CN", n_rannacher=2, solver="policy", monitor=False,
    )
    return S, V


def _solve_american(market, Smax, N, n_steps, scheme, solver="policy",
                    monitor=False, tol=1e-10, maxit=None):
    """Use the same solver controls for each American time integrator."""
    kwargs = dict(
        Smax=float(Smax), N=int(N), n_steps=int(n_steps), solver=solver,
        monitor=monitor, tol=tol, maxit=maxit,
    )
    if scheme == "TRBDF2":
        return solve_trbdf2(market, **kwargs)
    return solve_lcp(market, scheme=scheme, n_rannacher=2, **kwargs)


def _observed_order(previous_error, error, previous_scale, scale):
    """Return an empirical order only when both errors and scales permit it."""
    if (previous_error is None or min(previous_error, error) <= 0.0
            or previous_scale == scale):
        return None
    return float(np.log(previous_error / error) / np.log(previous_scale / scale))


def _binomial_value(market, n=4000):
    return float(binomial_american_put(
        market.S0, market.K, market.r, market.q, market.sigma, market.T, n
    ))


def _shape_metrics(S, V, gamma_tol=1e-8):
    """Measure the put's decreasing, convex profile using gamma=diff(V,2)/h².

    Negative-gamma counts ignore values in [-gamma_tol, 0] as numerical noise;
    the raw minimum gamma remains available without thresholding.
    """
    h = float(S[1] - S[0])
    delta = np.diff(V) / h
    gamma = np.diff(V, 2) / h**2
    return {
        "min_delta": float(np.min(delta)),
        "max_delta": float(np.max(delta)),
        "max_positive_delta": float(max(0.0, np.max(delta))),
        "min_gamma": float(np.min(gamma)),
        "negative_gamma_count": int(np.count_nonzero(gamma < -gamma_tol)),
        "gamma_tolerance": float(gamma_tol),
    }


def european_benchmark(market, Smax=400.0, N=800, n_steps=400, scheme="CN"):
    """Obstacle-free price against the European closed form."""
    V, S = solve_european_linear(
        market, Smax=float(Smax), N=int(N), n_steps=int(n_steps),
        scheme=scheme, n_rannacher=2,
    )
    exact = european_put(S, market.K, market.r, market.q, market.sigma, market.T)
    error = V[1:-1] - exact[1:-1]
    return {
        "scheme": scheme, "S": S, "V": V, "exact": exact,
        "max_err": float(np.max(np.abs(error))),
        "l2_err": float(np.sqrt(np.mean(error**2))),
        "spot_abs_error": abs(value_at(S, V, market.S0) - float(european_put(
            market.S0, market.K, market.r, market.q, market.sigma, market.T
        ))),
    }


def peclet_sweep(market, Smax=400.0, N=800, n_steps=100,
                 sigmas=(0.05, 0.1, 0.2, 0.4)):
    """Compare both off-diagonal signs and price errors across cell Peclet.

    A sign defect identifies a loss of the spatial M-matrix condition; price
    agreement alone does not prove monotonicity. Absolute Pe covers either
    sign of the drift, so both off-diagonals are inspected.
    """
    S, _ = make_grid(Smax, N)
    rows = []
    for sigma in sigmas:
        m = replace(market, sigma=float(sigma))
        _, _, pe = coefficients(S, m.r, m.q, m.sigma)
        _, (cl, _, cu) = build_central_spatial_operator(S, m.r, m.q, m.sigma)
        _, (fl, _, fu) = build_spatial_operator(S, m.r, m.q, m.sigma)
        Vf, Sf, _, _, rf = solve_lcp(
            m, Smax=float(Smax), N=int(N), n_steps=int(n_steps),
            scheme="CN", n_rannacher=2, operator="fitted", monitor=False,
        )
        Vc, Sc, _, _, rc = solve_lcp(
            m, Smax=float(Smax), N=int(N), n_steps=int(n_steps),
            scheme="CN", n_rannacher=2, operator="central", monitor=False,
        )
        binom = _binomial_value(m)
        fitted_value, central_value = value_at(Sf, Vf, m.S0), value_at(Sc, Vc, m.S0)
        rows.append({
            "sigma": float(sigma),
            "Pe_max": float(np.max(np.abs(pe[1:-1]))),
            "central_max_lower_offdiag": float(np.max(cl[1:-1])),
            "fitted_max_lower_offdiag": float(np.max(fl[1:-1])),
            "central_max_offdiag": float(max(np.max(cl[1:-1]), np.max(cu[1:-1]))),
            "fitted_max_offdiag": float(max(np.max(fl[1:-1]), np.max(fu[1:-1]))),
            "V_fitted": fitted_value, "V_central": central_value,
            "V_binomial": binom,
            "fitted_binomial_abs_error": abs(fitted_value - binom),
            "central_binomial_abs_error": abs(central_value - binom),
            "fitted_central_max_diff": float(np.max(np.abs(Vf - Vc))),
            "fitted_residual": float(rf), "central_residual": float(rc),
        })
    threshold = float(np.sqrt(abs(market.r - market.q)))
    return rows, threshold


def spatial_refinement(market, Smax=400.0, n_steps=2000, grids=(200, 400, 800, 1600),
                       ref_N=3200, ref_steps=4000):
    """Refine space at fixed dt; report spot and continuation-region errors."""
    Sref, Vref = make_reference(market, Smax, ref_N, ref_steps)
    ref0 = value_at(Sref, Vref, market.S0)
    rows = []
    for N in grids:
        V, S, _, iters, residual = _solve_american(market, Smax, N, n_steps, "CN")
        e0 = abs(value_at(S, V, market.S0) - ref0)
        e_sm = _smooth_region_error(S, V, Sref, Vref, 1.1 * market.K, 2.5 * market.K)
        h = float(Smax / N)
        prev = rows[-1] if rows else None
        rows.append({
            "N": int(N), "h": h, "e0": e0, "e_smooth": e_sm,
            "order": _observed_order(prev["e0"], e0, prev["h"], h) if prev else None,
            "smooth_order": _observed_order(prev["e_smooth"], e_sm, prev["h"], h) if prev else None,
            "error_decreased": bool(e0 < prev["e0"]) if prev else None,
            "residual": float(residual), "policy_iters": int(iters),
        })
    return rows, Sref, Vref


def temporal_refinement(market, Smax=400.0, N=1600,
                        steps=(50, 100, 200, 400), ref_steps=4000):
    """Compare BE, CN+Rannacher and TR-BDF2 on the same spatial grid."""
    Sref, Vref = make_reference(market, Smax, N, ref_steps)
    ref0 = value_at(Sref, Vref, market.S0)
    results = {}
    for scheme in ("BE", "CN", "TRBDF2"):
        rows = []
        for M in steps:
            V, S, _, iters, residual = _solve_american(market, Smax, N, M, scheme)
            e0 = abs(value_at(S, V, market.S0) - ref0)
            e_sm = _smooth_region_error(S, V, Sref, Vref, 1.1 * market.K, 2.5 * market.K)
            dt = float(market.T / M)
            prev = rows[-1] if rows else None
            rows.append({
                "M": int(M), "dt": dt, "e0": e0, "e_smooth": e_sm,
                "order": _observed_order(prev["e0"], e0, prev["dt"], dt) if prev else None,
                "error_decreased": bool(e0 < prev["e0"]) if prev else None,
                "residual": float(residual), "policy_iters": int(iters),
                "reference": f"CN + 2 full BE startup steps; N={int(N)}, M={int(ref_steps)}",
            })
        results[scheme] = rows
    return results, Sref, Vref


def temporal_refinement_european(market, Smax=400.0, N=6400,
                                 steps=(10, 20, 40, 80)):
    """Control for time-integrator order against the European closed form.

    The fixed spatial error remains present; empirical orders can flatten
    once temporal errors reach that floor.
    """
    exact = european_put(Smax * np.arange(N + 1) / N,
                         market.K, market.r, market.q, market.sigma, market.T)
    exact0 = float(european_put(
        market.S0, market.K, market.r, market.q, market.sigma, market.T
    ))
    results = {}
    for scheme in ("BE", "CN", "TRBDF2"):
        rows = []
        for M in steps:
            V, S = solve_european_linear(
                market, Smax=float(Smax), N=int(N), n_steps=int(M),
                scheme=scheme, n_rannacher=2,
            )
            e0, dt = abs(value_at(S, V, market.S0) - exact0), float(market.T / M)
            mask = (S >= 1.1 * market.K) & (S <= 2.5 * market.K)
            prev = rows[-1] if rows else None
            rows.append({
                "M": int(M), "dt": dt, "e0": e0,
                "e_smooth": float(np.max(np.abs(V[mask] - exact[mask]))) if np.any(mask) else None,
                "order": _observed_order(prev["e0"], e0, prev["dt"], dt) if prev else None,
                "error_decreased": bool(e0 < prev["e0"]) if prev else None,
            })
        results[scheme] = rows
    return results


def stress_near_expiry_atm(market, Smax=400.0, N=2000, n_steps=400):
    """Probe final-level convexity near K and compare independent spot prices.

    Gamma is the second difference divided by h squared. Counts use gamma
    below -1e-8 to exclude numerical noise; minimum gamma is unthresholded.
    Negative gamma diagnoses lost convexity. Max absolute second difference
    also contains legitimate curvature and does not alone prove oscillation.
    """
    out = {}
    for label, scheme, n_start in (
        ("CN + Rannacher", "CN", 2),
        ("CN no start-up", "CN", 0),
        ("TRBDF2 (no start-up)", "TRBDF2", 0),
    ):
        if scheme == "TRBDF2":
            result = _solve_american(market, Smax, N, n_steps, scheme)
        else:
            result = solve_lcp(
                market, Smax=float(Smax), N=int(N), n_steps=int(n_steps),
                scheme=scheme, n_rannacher=n_start, solver="policy", monitor=False,
            )
        V, S, _, iters, residual = result
        h = float(S[1] - S[0])
        mask = (S[1:-1] > 0.85 * market.K) & (S[1:-1] < 1.15 * market.K)
        if not np.any(mask):
            raise ValueError("the near-strike window contains no interior nodes")
        dd = np.diff(V, 2)[mask]
        gamma = dd / h**2
        out[label] = {
            "S": S, "V": V, "h": h,
            "value_at_S0": value_at(S, V, market.S0),
            "max_abs_second_diff_near_K": float(np.max(np.abs(dd))),
            "negative_gamma_count_near_K": int(np.count_nonzero(gamma < -1e-8)),
            "min_gamma_near_K": float(np.min(gamma)),
            "gamma_tolerance": 1e-8,
            "max_obstacle_violation": float(np.max(np.maximum(np.maximum(market.K - S, 0.0) - V, 0.0))),
            "residual": float(residual), "policy_iters": int(iters),
        }
    out["binomial"] = _binomial_value(market)
    for result in out.values():
        if isinstance(result, dict):
            result["binomial_abs_error"] = abs(result["value_at_S0"] - out["binomial"])
    out["market"] = asdict(market)
    out["gamma_window"] = (0.85 * market.K, 1.15 * market.K)
    out["diagnostic_level"] = "final time level"
    return out


def penalty_vs_complementarity(market, Smax=400.0, N=800, n_steps=100,
                               penalty=1e6):
    """Matched CN+Rannacher solves and a penalty-parameter convergence sweep.

    Obstacle violations are measured at the final time level, not maximized
    over the trajectory. Both methods use two Rannacher startup intervals,
    identical spatial grids and identical nominal time steps.
    """
    Vc, Sc, _, _, residual = _solve_american(market, Smax, N, n_steps, "CN")
    if not np.isfinite(penalty) or penalty <= 0.0:
        raise ValueError("penalty must be finite and positive")
    sweep, selected = [], None
    for rho in sorted({1e3, 1e4, 1e5, 1e6, float(penalty)}):
        Vp, Sp, _, iters = solve_penalty(
            market, Smax=float(Smax), N=int(N), n_steps=int(n_steps),
            scheme="CN", n_rannacher=2, penalty=rho,
        )
        diff = float(np.max(np.abs(Vc - Vp)))
        violation = float(np.max(np.maximum(np.maximum(market.K - Sp, 0.0) - Vp, 0.0)))
        prev = sweep[-1] if sweep else None
        row = {
            "penalty": rho, "max_diff": diff,
            "value_diff_at_S0": abs(value_at(Sc, Vc, market.S0) - value_at(Sp, Vp, market.S0)),
            "max_violation": violation, "penalty_iters": int(iters),
            "order": _observed_order(prev["max_diff"], diff, 1.0 / prev["penalty"], 1.0 / rho) if prev else None,
            "error_decreased": bool(diff < prev["max_diff"]) if prev else None,
            "violation_decreased": bool(violation < prev["max_violation"]) if prev else None,
        }
        sweep.append(row)
        if rho == float(penalty):
            selected = {"V_penalty": Vp, **row}
    return {
        "S": Sc, "V_complementarity": Vc,
        "V_penalty": selected["V_penalty"],
        "max_diff": selected["max_diff"],
        "value_diff_at_S0": selected["value_diff_at_S0"],
        "max_violation": selected["max_violation"],
        "penalty_iters": selected["penalty_iters"],
        "penalty_sweep": sweep,
        "violation_measure": "max(max(payoff - V, 0)) at final time level",
        "scheme": "CN", "n_rannacher": 2, "N": int(N), "n_steps": int(n_steps),
        "complementarity_residual": float(residual),
    }


def stress_low_vol(market, Smax=400.0, N=2000, n_steps=400):
    """Resolve the exercise boundary and compare against a CRR spot price."""
    V, S, _, iters, residual = _solve_american(market, Smax, N, n_steps, "CN")
    B, lo, hi = extract_free_boundary(S, V, np.maximum(market.K - S, 0.0))
    value, binom = value_at(S, V, market.S0), _binomial_value(market)
    return {
        "S": S, "V": V, "value_at_S0": value, "binomial": binom,
        "binomial_abs_error": abs(value - binom),
        "B": B, "bracket": (lo, hi), "bracket_width": float(hi - lo),
        "residual": float(residual), "policy_iters": int(iters),
        **_shape_metrics(S, V),
    }


def stress_smax_sweep(market, smax_values=(120.0, 150.0, 200.0, 300.0, 400.0, 600.0, 800.0),
                      h=0.2, n_steps=400):
    """Vary the artificial boundary at fixed h and dt.

    Domains must be integer multiples of h so the spacing is exactly shared.
    Differences use the largest requested domain, regardless of input order.
    """
    if not np.isfinite(h) or h <= 0.0:
        raise ValueError("h must be finite and positive")
    rows = []
    for Smax in smax_values:
        if not np.isfinite(Smax) or Smax <= max(market.S0, market.K):
            raise ValueError("each Smax must exceed both the spot and strike")
        N = int(round(Smax / h))
        if N < 2 or not np.isclose(N * h, Smax, rtol=0.0, atol=1e-10 * max(1.0, Smax)):
            raise ValueError("each Smax must be an integer multiple of h")
        V, S, *_ = _solve_american(market, Smax, N, n_steps, "CN")
        rows.append({"Smax": float(Smax), "N": N, "h": float(Smax / N),
                     "value": value_at(S, V, market.S0)})
    if not rows:
        raise ValueError("smax_values must contain at least one domain")
    reference = max(rows, key=lambda row: row["Smax"])
    for row in rows:
        row["abs_diff_from_largest"] = abs(row["value"] - reference["value"])
        row["reference_Smax"] = reference["Smax"]
    return rows


def stability_checks(market, Smax=400.0, N=400, n_steps=10, theta=0.5,
                     scheme="CN", tol=1e-10):
    """Inspect the theta-step matrix and test the chosen integrator's output.

    The matrix probe uses the supplied theta; its sign conditions alone do
    not make the CN explicit right-hand-side operator nonnegative.
    """
    S, _ = make_grid(Smax, N)
    _, (lower, diag, upper) = build_spatial_operator(S, market.r, market.q, market.sigma)
    dt = market.T / n_steps
    lower, diag, upper = lower[1:-1], diag[1:-1], upper[1:-1]
    mdiag = 1.0 + theta * dt * diag
    rhs_entries = np.concatenate((
        np.array([0.0, 1.0]), 1.0 - (1.0 - theta) * dt * diag,
        -(1.0 - theta) * dt * lower, -(1.0 - theta) * dt * upper,
    ))
    V, S, _, _, residual = _solve_american(market, Smax, N, n_steps, scheme, tol=tol)
    g = np.maximum(market.K - S, 0.0)
    return {
        "off_diagonal_nonpositive": bool(np.all(theta * lower <= 0.0) and np.all(theta * upper <= 0.0)),
        "diagonal_positive": bool(np.all(mdiag > 0.0)),
        "diagonal_dominance_margin": float(min(1.0, np.min(mdiag - theta * dt * (np.abs(lower) + np.abs(upper))))),
        "cn_rhs_min_entry": float(np.min(rhs_entries)),
        "matrix_theta": float(theta), "scheme": scheme,
        "slack_min": float(np.min(V - g)),
        "value_min": float(np.min(V)), "value_max": float(np.max(V)),
        "bound_ok": bool(np.min(V) >= -tol and np.max(V) <= market.K + tol),
        "residual": float(residual),
    }


def fidelity_diagnostics(market, Smax=400.0, N=800, n_steps=200):
    """Price fidelity and an independent policy-versus-PSOR LCP comparison."""
    V, S, hist, iters, residual = _solve_american(market, Smax, N, n_steps, "CN", monitor=True)
    g = np.maximum(market.K - S, 0.0)
    slack, shape = V - g, _shape_metrics(S, V)
    taus = np.linspace(0.05, 1.0, 8) * market.T
    dt0 = market.T / n_steps
    vals = []
    for tau in taus:
        Vt, St, *_ = _solve_american(
            replace(market, T=float(tau)), Smax, N,
            max(1, int(round(tau / dt0))), "CN",
        )
        vals.append((float(tau), value_at(St, Vt, market.S0)))
    tau_increments = np.diff([value for _, value in vals])
    B, lo, hi = extract_free_boundary(S, V, g)
    european = european_put(S, market.K, market.r, market.q, market.sigma, market.T)
    value, binom = value_at(S, V, market.S0), _binomial_value(market)

    # Matching matrices and discretization isolate the algebraic LCP solver.
    comparison_N, comparison_steps, solver_tol = min(int(N), 200), min(int(n_steps), 100), 1e-10
    Vpolicy, Spolicy, _, policy_iters, policy_res = _solve_american(
        market, Smax, comparison_N, comparison_steps, "CN", tol=solver_tol,
    )
    Vpsor, Spsor, _, psor_iters, psor_res = _solve_american(
        market, Smax, comparison_N, comparison_steps, "CN", solver="psor",
        tol=solver_tol, maxit=20000,
    )
    comparison = {
        "N": comparison_N, "h": float(Smax / comparison_N),
        "n_steps": comparison_steps, "scheme": "CN", "n_rannacher": 2,
        "tol": solver_tol, "psor_maxit": 20000,
        "max_diff": float(np.max(np.abs(Vpolicy - Vpsor))),
        "value_diff_at_S0": abs(value_at(Spolicy, Vpolicy, market.S0) - value_at(Spsor, Vpsor, market.S0)),
        "policy_residual": float(policy_res), "psor_residual": float(psor_res),
        "policy_iters": int(policy_iters), "psor_iters": int(psor_iters),
        "policy_converged": bool(policy_res <= solver_tol),
        "psor_converged": bool(psor_res <= solver_tol),
    }
    return {
        "S": S, "V": V, "history": hist,
        "slack_min": float(np.min(slack)), "slack_max": float(np.max(slack)),
        "monotone_in_S": bool(np.all(np.diff(V) <= 1e-12)),
        "monotone_in_tau": bool(np.all(tau_increments >= -1e-10)),
        "max_tau_decrease": float(max(0.0, -np.min(tau_increments))),
        "tau_values": vals, "boundary": B, "bracket": (lo, hi),
        "bracket_width": float(hi - lo),
        "exercise_premium": value - float(european_put(
            market.S0, market.K, market.r, market.q, market.sigma, market.T
        )),
        "max_obstacle_violation": float(max(0.0, -np.min(slack))),
        "max_european_shortfall": float(np.max(np.maximum(european - V, 0.0))),
        "european_comparison": "full-line closed form versus finite-domain American value with zero right-boundary approximation",
        "violation_measure": "obstacle violations measured at final time level",
        "value_min": float(np.min(V)), "value_max": float(np.max(V)),
        "bound_ok": bool(np.min(V) >= -1e-10 and np.max(V) <= market.K + 1e-10),
        "value_at_S0": value, "binomial": binom,
        "binomial_abs_error": abs(value - binom),
        "residual": float(residual), "total_policy_iters": int(iters),
        "max_history_residual": float(max((entry["residual"] for entry in hist), default=residual)),
        "solver_comparison": comparison, **shape,
    }


def cost_comparison(market, Smax=400.0, N=1200, target=1e-3, ref_steps=2000):
    """Time each integrator against a fresh reference on the same spatial grid.

    ``err`` and ``target_met`` concern this temporal reference. The separate
    binomial error includes spatial, temporal, domain and tree-reference error.
    A halved-reference-step check quantifies reference sensitivity. Candidates
    stop at 1600 steps, always below ref_steps; an unmet target stays explicit.
    """
    if not np.isfinite(target) or target <= 0.0:
        raise ValueError("target must be finite and positive")
    candidates = [M for M in (25, 50, 100, 200, 400, 800, 1600) if M < ref_steps]
    if not candidates:
        raise ValueError("ref_steps must exceed the smallest cost-study candidate (25)")
    Sref, Vref = make_reference(market, Smax, N, ref_steps)
    ref0 = value_at(Sref, Vref, market.S0)
    Shalf, Vhalf = make_reference(market, Smax, N, max(1, int(ref_steps) // 2))
    ref_diff = abs(ref0 - value_at(Shalf, Vhalf, market.S0))
    binom = _binomial_value(market)
    reference = f"fitted CN + 2 full BE startup steps; same Smax={Smax:g}, N={int(N)}, M={int(ref_steps)}"
    out = {}
    for scheme in ("BE", "CN", "TRBDF2"):
        rows = []
        for M in candidates:
            t0 = time.perf_counter()
            V, S, _, iters, residual = _solve_american(market, Smax, N, M, scheme)
            wall = time.perf_counter() - t0
            value, dt = value_at(S, V, market.S0), float(market.T / M)
            err, binom_err = abs(value - ref0), abs(value - binom)
            prev = rows[-1] if rows else None
            rows.append({
                "M": M, "dt": dt, "err": err, "wall": float(wall),
                "policy_iters": int(iters), "residual": float(residual),
                "value_at_S0": value, "target": float(target), "target_met": bool(err <= target),
                "error_decreased": bool(err < prev["err"]) if prev else None,
                "order": _observed_order(prev["err"], err, prev["dt"], dt) if prev else None,
                "reference": reference, "reference_value": ref0,
                "reference_refinement_diff": ref_diff,
                "reference_resolved_for_target": bool(ref_diff <= 0.25 * target),
                "binomial_value": binom, "binomial_steps": 4000,
                "binomial_abs_error": binom_err, "binomial_target_met": bool(binom_err <= target),
                "reference_binomial_abs_error": abs(ref0 - binom),
            })
            if err <= target:
                break
        out[scheme] = rows
    return out, ref0
