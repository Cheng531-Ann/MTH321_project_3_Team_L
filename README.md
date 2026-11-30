# Finite-maturity American put as a parabolic LCP

This project solves

```text
g(S) = max(K-S, 0)
min(V-g, V_tau-L_BS V) = 0,       V(S,0) = g(S)
L_BS V = 0.5*sigma^2*S^2*V_SS + (r-q)*S*V_S - r*V
V(0,tau) = K,                    V(Smax,tau) = 0
```

`tau = T-t` is remaining maturity. `V` is the option value and `V_tau`
is its partial derivative with respect to remaining maturity. The exercise
boundary is inferred from the solution, not prescribed.

## Run

Use Python 3.11+ and install the numerical dependencies:

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python run_all.py
```

The driver generates fresh CSV tables, PNG figures, LaTeX table fragments,
a machine-readable results summary and a Markdown interpretation under
`output/`. Actual Python/library versions and run parameters are recorded
with each run. No saved historical baseline is needed.

## Reading order and responsibilities

```text
american_lcp/
  grid.py           Market, uniform grid and stable Bernoulli fitting
  operators.py      Spatial matrices and Dirichlet rows only
  solvers.py        Policy iteration, PSOR and complementarity residual
  pricing.py        Shared BE/CN/TR-BDF2 time stepping and penalty pricing
  free_boundary.py  Exercise-boundary estimate and grid bracket
  benchmarks.py     European closed form and American CRR references
  experiments.py    Verification, refinement, stress, stability, fidelity, cost
  plotting.py       Figures for the same experiments
run_all.py          Original experiment sequence; tables, figures and summary
tests/test_numerics.py  Mathematical checks and regression tests for corrections
```

Start with `pricing.solve_lcp`, then `_march`, `solvers.policy_iteration`,
`operators.build_spatial_operator` and `free_boundary.extract_free_boundary`.

```python
import numpy as np
from american_lcp import Market, solve_lcp

market = Market(S0=100, K=100, r=0.05, q=0, sigma=0.2, T=1)
V, S, history, iterations, residual = solve_lcp(
    market, Smax=400, N=800, n_steps=200, scheme="CN"
)
price = float(np.interp(market.S0, S, V))
```

The public package interface is `Market`, `solve_lcp`, `solve_trbdf2`,
`solve_penalty` and `solve_european_linear`. Import mathematical helpers
from their defining modules. Pricing functions have moved out of
`operators.py`; import them from the package or `pricing.py`.

## Numerical choices

- The fitted operator `A` approximates `-L_BS`. Its interior off-diagonals
  are nonpositive and its row sum is `r`. Boundary rows are genuinely zero
  until Dirichlet identities are inserted into a time-step matrix.
- BE uses `(I+dt*A)V_new=V_old`. CN uses
  `(I+dt*A/2)V_new=(I-dt*A/2)V_old`, with an obstacle at each time level.
- CN defaults to two **full backward-Euler startup steps** of size `dt`.
  This is the project's smoothing convention, rather than BE half-steps.
  Set `n_rannacher=0` for the no-startup stress control.
- TR-BDF2 uses a trapezoidal half-step and a BDF2 full step, enforcing the
  obstacle at both stages. Its linear integrator is second order and
  L-stable; measured American convergence and convexity are checked rather
  than inferred from linear stability.
- The LCP tolerance is `1e-10` for `||min(M V-F,V-g)||_inf`. Policy iteration
  and PSOR both raise on nonconvergence. Their default limits are 200 linear
  solves and 20,000 sweeps respectively; PSOR uses `omega=1.2`.
- The penalty equation is `V_tau-L_BS V-penalty*(g-V)_+=0`. Its nonlinear
  residual is checked relative to `max(1,||F||_inf)` with tolerance `1e-10`.
  Penalty and complementarity comparisons use identical grids, CN steps
  and startup. The reported obstacle violation is at the final time level.
- `monitor=True` stores boundary history; use `False` for convergence/cost
  runs. Unused callbacks, general-theta overrides and selective-time
  monitoring have been removed.

The supported market has finite positive `S0`, `K`, `sigma` and `T`, with
nonnegative rates `r` and dividend yield `q`. `Smax` must exceed `S0` and `K`.
The zero upper boundary is a truncation approximation. Exercise extraction
assumes a contiguous put exercise region and uses square-root slack
extrapolation; its bracket is a discrete contact bracket, not a rigorous
confidence interval for the continuous boundary.

## Experiments and interpretation

The original sequence is retained: European benchmark; spatial refinement;
American temporal refinement; European temporal refinement; stress tests;
stability checks; fidelity diagnostics; cost comparison.

Additional measurements strengthen those same experiments:

- American temporal refinement includes TR-BDF2 alongside BE and CN.
- Near-expiry tests report gamma minima and negative-gamma counts near the
  strike, with a stated tolerance. A large absolute second difference alone
  is not treated as proof of oscillation.
- The domain sweep holds `h=0.2` fixed and changes `N` with `Smax`. Smaller
  domains expose truncation effects; differences are measured against the
  largest requested domain on the same spatial spacing and time grid.
- The penalty sweep measures price differences and violations as the penalty
  increases, with the startup schedule matched to the LCP reference.
- Fidelity checks compare policy iteration and PSOR on the same moderate grid
  and compare the American price with a freshly computed CRR reference.
- Cost comparisons report whether each scheme actually meets the error target.
  Their reference is a fine CN solve on the same spatial grid. This primarily
  measures temporal error, with finite reference error still present.

The European exact formula verifies the shared spatial operator and time
integrators without an exercise boundary. The American binomial reference
checks early-exercise pricing independently. The corrected Richardson helper
uses `2*V(2n)-V(n)`; it is tested algebraically but not used as a guaranteed
second-order American reference because CRR errors can oscillate.

Observed orders are computed from each fresh run. Spatial studies retain a
small finite time error; European temporal studies retain finite spatial
error; a single observed order is not proof of asymptotic convergence.
Matrix signs and finite numerical checks do not prove unconditional CN
monotonicity. Wall-clock timings are machine-dependent single-run observations.

SciPy supplies sparse direct solves/factorization and the normal CDF; the
spatial stencil, time updates, policy selection, PSOR sweep, penalty
iteration, boundary estimator and experiments are implemented in this project.
