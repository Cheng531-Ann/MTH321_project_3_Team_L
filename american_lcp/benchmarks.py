"""Independent references: European closed form and CRR American put."""

from __future__ import annotations

import numpy as np
from scipy.stats import norm


def european_put(S, K, r, q, sigma, tau):
    """Black--Scholes put for S >= 0, sigma > 0 and remaining maturity >= 0.

    Inputs must be finite, K positive, and r and q nonnegative. ``S`` may
    be an array; at expiry the payoff is returned, including at S = 0.
    """
    S = np.asarray(S, dtype=float)
    if not np.all(np.isfinite(S)) or not all(
        np.isfinite(value) for value in (K, r, q, sigma, tau)
    ):
        raise ValueError("European inputs must be finite")
    if np.any(S < 0.0) or K <= 0.0 or sigma <= 0.0 or tau < 0.0:
        raise ValueError("require S >= 0, K > 0, sigma > 0 and tau >= 0")
    if r < 0.0 or q < 0.0:
        raise ValueError("r and q must be nonnegative")
    if tau == 0.0:
        return np.maximum(K - S, 0.0)

    sq = sigma * np.sqrt(tau)
    with np.errstate(divide="ignore"):
        d1 = (np.log(S / K) + (r - q + 0.5 * sigma**2) * tau) / sq
    d2 = d1 - sq
    return K * np.exp(-r * tau) * norm.cdf(-d2) - S * np.exp(-q * tau) * norm.cdf(-d1)


def binomial_american_put(S0, K, r, q, sigma, T, n):
    """CRR American put, rejecting trees without valid risk-neutral weights.

    S0, K and sigma must be positive, T nonnegative, and r and q
    nonnegative. All parameters must be finite and n a positive integer.
    At T = 0 this returns the payoff without constructing a tree.
    """
    if not all(np.isfinite(value) for value in (S0, K, r, q, sigma, T)):
        raise ValueError("binomial inputs must be finite")
    if min(S0, K, sigma) <= 0.0 or T < 0.0 or r < 0.0 or q < 0.0:
        raise ValueError("require S0, K, sigma > 0 and r, q, T >= 0")
    if isinstance(n, (bool, np.bool_)) or not isinstance(n, (int, np.integer)) or n < 1:
        raise ValueError("n must be a positive integer")
    if T == 0.0:
        return float(max(K - S0, 0.0))

    dt = T / n
    step = sigma * np.sqrt(dt)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        up = np.expm1(step)
        down = np.expm1(-step)
        pu = (np.expm1((r - q) * dt) - down) / (up - down)
    if not np.isfinite(pu) or not 0.0 <= pu <= 1.0:
        raise ValueError("CRR risk-neutral probability is outside [0, 1]; increase n")
    disc = np.exp(-r * dt)

    # Log-space nodes avoid the zero-times-infinity product of separate powers.
    with np.errstate(over="ignore"):
        S = S0 * np.exp(step * (2 * np.arange(n + 1) - n))
    V = np.maximum(K - S, 0.0)
    for j in range(n - 1, -1, -1):
        V = disc * (pu * V[1:] + (1.0 - pu) * V[:-1])
        with np.errstate(over="ignore"):
            S = S0 * np.exp(step * (2 * np.arange(j + 1) - j))
        V = np.maximum(V, K - S)
    return float(V[0])


def binomial_american_extrapolated(S0, K, r, q, sigma, T, n):
    """Return 2*V(2n) - V(n), the first-order Richardson combination.

    CRR strike alignment can cause oscillations as n changes, so this
    algebraic correction does not guarantee second-order convergence.
    """
    v_n = binomial_american_put(S0, K, r, q, sigma, T, n)
    v_2n = binomial_american_put(S0, K, r, q, sigma, T, 2 * n)
    return 2.0 * v_2n - v_n
