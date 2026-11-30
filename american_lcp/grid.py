"""Market parameters, the uniform spatial grid, and the fitted Bernoulli
function used by the Scharfetter--Gummel exponential fitting."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Market:
    """Constant-coefficient Black--Scholes market data.

    Parameters
    ----------
    S0 : float
        Spot price used as the evaluation point for quantities of interest.
    K : float
        Strike price; all prices are reported in the same units as K.
    r : float
        Nonnegative risk-free rate (per year, continuously compounded).
    q : float
        Nonnegative continuous dividend yield (per year); q may exceed r.
    sigma : float
        Constant volatility (per sqrt(year)).
    T : float
        Maturity in years.
    """

    S0: float
    K: float
    r: float
    q: float = 0.0
    sigma: float = 0.2
    T: float = 1.0


    def __post_init__(self):
        values = (self.S0, self.K, self.r, self.q, self.sigma, self.T)
        if not all(np.isfinite(value) for value in values):
            raise ValueError("market parameters must be finite")
        if min(self.S0, self.K, self.sigma, self.T) <= 0.0:
            raise ValueError("S0, K, sigma and T must be positive")
        if self.r < 0.0 or self.q < 0.0:
            raise ValueError("r and q must be nonnegative")


def bernoulli(z):
    """Evaluate B(z) = z / (exp(z) - 1), with B(0) = 1.

    ``expm1`` resolves small arguments.  For |z| > 50 the decaying
    exponential avoids overflow; B(-z) = B(z) + z supplies negative inputs.
    Finite scalar and array inputs are accepted, preserving array shape.
    """
    z = np.asarray(z, dtype=float)
    if not np.all(np.isfinite(z)):
        raise ValueError("Bernoulli arguments must be finite")
    magnitude = np.abs(z)
    out = np.ones_like(z)
    moderate = (magnitude > 0.0) & (magnitude <= 50.0)
    out[moderate] = magnitude[moderate] / np.expm1(magnitude[moderate])
    large = magnitude > 50.0
    with np.errstate(under="ignore"):
        decay = np.exp(-magnitude[large])
    out[large] = magnitude[large] * decay / (1.0 - decay)
    out = np.where(z < 0.0, out + magnitude, out)
    return float(out) if z.ndim == 0 else out


def make_grid(Smax, N):
    """Return S_i = i*h, i = 0..N, for finite Smax > 0 and integer N >= 2."""
    if not np.isfinite(Smax) or Smax <= 0.0:
        raise ValueError("Smax must be finite and positive")
    if isinstance(N, (bool, np.bool_)) or not isinstance(N, (int, np.integer)) or N < 2:
        raise ValueError("N must be an integer >= 2")
    h = Smax / N
    S = np.linspace(0.0, Smax, N + 1)
    return S, h


def coefficients(S, r, q, sigma):
    """Return the diffusion ``a``, drift ``b`` and cell Peclet number ``Pe``.

    a_i = 0.5 sigma^2 S_i^2,  b_i = (r - q) S_i,  Pe_i = b_i h / a_i.
    At S = 0 both a and b vanish; the Peclet number is undefined there and is
    set to zero (the node is a Dirichlet row and never enters a stencil).
    """
    h = S[1] - S[0]
    a = 0.5 * sigma**2 * S**2
    b = (r - q) * S
    with np.errstate(divide="ignore", invalid="ignore"):
        pe = np.where(a != 0.0, b * h / a, 0.0)
    return a, b, pe
