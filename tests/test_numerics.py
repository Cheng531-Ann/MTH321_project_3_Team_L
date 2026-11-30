"""Fresh mathematical and independent pricing checks; no saved output baselines.

Run with ``python -m unittest discover -s tests -v``.
"""

import unittest
from unittest.mock import call, patch

import numpy as np
import scipy.sparse as sp

from american_lcp import experiments
from american_lcp.benchmarks import (
    binomial_american_extrapolated,
    binomial_american_put,
    european_put,
)
from american_lcp.grid import Market, bernoulli, make_grid
from american_lcp.operators import (
    apply_dirichlet,
    build_central_spatial_operator,
    build_spatial_operator,
)
from american_lcp.pricing import (
    solve_european_linear,
    solve_lcp,
    solve_penalty,
    solve_trbdf2,
)
from american_lcp.solvers import complementarity_residual, policy_iteration, psor


class GridAndBernoulliTests(unittest.TestCase):
    def test_market_validates_positive_and_finite_parameters(self):
        base = dict(S0=100.0, K=100.0, r=0.05, q=0.0, sigma=0.2, T=1.0)
        for name in ("S0", "K", "sigma", "T"):
            for value in (0.0, -1.0):
                with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                    Market(**{**base, name: value})
        for name in base:
            for value in (np.nan, np.inf, -np.inf):
                with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                    Market(**{**base, name: value})
        for name in ("r", "q"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                Market(**{**base, name: -0.01})
        self.assertEqual(Market(**{**base, "r": 0.0, "q": 2.0}).q, 2.0)

    def test_grid_requires_positive_finite_domain_and_integer_intervals(self):
        for value in (0.0, -1.0, np.nan, np.inf):
            with self.subTest(Smax=value), self.assertRaises(ValueError):
                make_grid(value, 10)
        for value in (0, 1, -1, 2.5, 3.0, True):
            with self.subTest(N=value), self.assertRaises(ValueError):
                make_grid(200.0, value)
        S, h = make_grid(200.0, np.int64(100))
        self.assertEqual(h, 2.0)
        np.testing.assert_array_equal(S, np.arange(0.0, 202.0, 2.0))

    def test_bernoulli_zero_tiny_and_shape(self):
        self.assertEqual(bernoulli(0.0), 1.0)
        self.assertIsInstance(bernoulli(0.0), float)
        tiny = np.array([[-1e-8, -1e-14], [1e-14, 1e-8]])
        expected = 1.0 - tiny / 2.0 + tiny**2 / 12.0
        actual = bernoulli(tiny)
        self.assertEqual(actual.shape, tiny.shape)
        np.testing.assert_allclose(actual, expected, rtol=0.0, atol=3e-16)

    def test_bernoulli_identity_and_extremes_without_overflow(self):
        positive = np.array([1e-12, 0.1, 1.0, 10.0, 50.0, 51.0, 100.0, 1000.0])
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            np.testing.assert_allclose(
                bernoulli(-positive), bernoulli(positive) + positive,
                rtol=2e-15, atol=0.0,
            )
            largest = np.finfo(float).max
            extremes = bernoulli(np.array([-largest, -1000.0, 1000.0, largest]))
        self.assertTrue(np.all(np.isfinite(extremes)))
        np.testing.assert_array_equal(extremes, [largest, 1000.0, 0.0, 0.0])
        self.assertAlmostEqual(bernoulli(1.0), 1.0 / np.expm1(1.0))
        self.assertAlmostEqual(bernoulli(100.0) / (100.0 * np.exp(-100.0)), 1.0)

    def test_bernoulli_rejects_nonfinite_input(self):
        for value in (np.nan, np.inf, -np.inf, [0.0, np.nan]):
            with self.subTest(value=value), self.assertRaises(ValueError):
                bernoulli(value)


class BenchmarkTests(unittest.TestCase):
    def test_european_known_value_zero_spot_and_expiry(self):
        # Standard independent Black--Scholes example, S=K=100, r=.05, vol=.2.
        self.assertAlmostEqual(
            float(european_put(100.0, 100.0, 0.05, 0.0, 0.2, 1.0)),
            5.573526022256971, places=10,
        )
        self.assertAlmostEqual(
            float(european_put(0.0, 100.0, 0.05, 0.0, 0.2, 1.0)),
            100.0 * np.exp(-0.05),
        )
        np.testing.assert_array_equal(
            european_put([0.0, 80.0, 100.0, 120.0], 100.0, 0.05, 0.0, 0.2, 0.0),
            [100.0, 20.0, 0.0, 0.0],
        )

    def test_european_rejects_invalid_inputs(self):
        base = dict(S=100.0, K=100.0, r=0.05, q=0.0, sigma=0.2, tau=1.0)
        invalid = {
            "S": (-1.0, np.nan, np.inf, [0.0, np.nan]),
            "K": (0.0, -1.0, np.nan, np.inf),
            "r": (-0.01, np.nan, np.inf),
            "q": (-0.01, np.nan, np.inf),
            "sigma": (0.0, -0.2, np.nan, np.inf),
            "tau": (-1.0, np.nan, np.inf),
        }
        for name, values in invalid.items():
            for value in values:
                with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                    european_put(**{**base, name: value})
        with self.assertRaises(ValueError):
            european_put(100.0, 100.0, 0.05, 0.0, 0.0, 0.0)

    def test_binomial_expiry_and_known_american_reference(self):
        self.assertEqual(binomial_american_put(80, 100, 0.05, 0, 0.2, 0, 10), 20.0)
        self.assertEqual(binomial_american_put(120, 100, 0.05, 0, 0.2, 0, 10), 0.0)
        price = binomial_american_put(100, 100, 0.05, 0, 0.2, 1, 400)
        # This canonical American put is about 6.09; this is not a saved PDE result.
        self.assertAlmostEqual(price, 6.09, delta=0.02)
        self.assertGreater(price, float(european_put(100, 100, 0.05, 0, 0.2, 1)))

    def test_binomial_rejects_invalid_inputs_and_probabilities(self):
        base = dict(S0=100.0, K=100.0, r=0.05, q=0.0, sigma=0.2, T=1.0, n=10)
        invalid = {
            "S0": (0.0, -1.0, np.nan, np.inf),
            "K": (0.0, -1.0, np.nan, np.inf),
            "r": (-0.01, np.nan, np.inf),
            "q": (-0.01, np.nan, np.inf),
            "sigma": (0.0, -0.2, np.nan, np.inf),
            "T": (-1.0, np.nan, np.inf),
            "n": (0, -1, 2.5, 3.0, True),
        }
        for name, values in invalid.items():
            for value in values:
                with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                    binomial_american_put(**{**base, name: value})
        for changes in ({"r": 1.0, "n": 1}, {"q": 1.0, "n": 1}):
            with self.subTest(changes=changes), self.assertRaisesRegex(ValueError, "probability"):
                binomial_american_put(**{**base, **changes})

    def test_extrapolation_uses_twice_fine_minus_coarse(self):
        args = (100.0, 100.0, 0.05, 0.0, 0.2, 1.0)
        with patch("american_lcp.benchmarks.binomial_american_put", side_effect=[7.0, 6.5]) as tree:
            price = binomial_american_extrapolated(*args, 40)
        self.assertEqual(price, 6.0)
        self.assertEqual(tree.call_args_list, [call(*args, 40), call(*args, 80)])

    def test_extrapolation_cancels_a_mock_first_order_error(self):
        args = (100.0, 100.0, 0.05, 0.0, 0.2, 1.0)

        def first_order_tree(*values):
            return 6.0 + 3.0 / values[-1]

        with patch("american_lcp.benchmarks.binomial_american_put", side_effect=first_order_tree):
            self.assertAlmostEqual(binomial_american_extrapolated(*args, 20), 6.0)


class OperatorAndSolverTests(unittest.TestCase):
    def test_fitted_signs_row_sums_and_zero_boundary_rows(self):
        S, _ = make_grid(200.0, 40)
        for q in (0.0, 0.2):
            with self.subTest(q=q):
                A, (lower, diag, upper) = build_spatial_operator(S, 0.05, q, 0.03)
                self.assertTrue(np.all(lower[1:-1] <= 0.0))
                self.assertTrue(np.all(upper[1:-1] <= 0.0))
                self.assertTrue(np.all(diag[1:-1] > 0.0))
                np.testing.assert_allclose(A.toarray()[[0, -1]], 0.0, atol=0.0)
                np.testing.assert_allclose(np.asarray(A.sum(axis=1)).ravel()[1:-1], 0.05, atol=1e-12)
                np.testing.assert_array_equal(A.diagonal(-1), lower[1:])
                np.testing.assert_array_equal(A.diagonal(), diag)
                np.testing.assert_array_equal(A.diagonal(1), upper[:-1])

    def test_central_row_sums_zero_boundary_and_sign_control(self):
        S, _ = make_grid(200.0, 40)
        for sigma in (0.03, 0.3):
            with self.subTest(sigma=sigma):
                A, (lower, diag, upper) = build_central_spatial_operator(S, 0.05, 0.0, sigma)
                np.testing.assert_allclose(A.toarray()[[0, -1]], 0.0, atol=0.0)
                np.testing.assert_allclose(np.asarray(A.sum(axis=1)).ravel()[1:-1], 0.05, atol=1e-12)
                if sigma == 0.03:
                    self.assertGreater(lower[1], 0.0)
                else:
                    self.assertTrue(np.all(lower[1:-1] <= 0.0))
                    self.assertTrue(np.all(upper[1:-1] <= 0.0))
                self.assertTrue(np.all(diag[1:-1] > 0.0))

    def test_dirichlet_returns_copies(self):
        M = sp.csr_matrix([[3.0, -1.0, 0.0], [-1.0, 4.0, -1.0], [0.0, -1.0, 3.0]])
        F = np.array([1.0, 2.0, 3.0])
        before_M, before_F = M.toarray().copy(), F.copy()
        matrix, rhs = apply_dirichlet(M, F, 10.0, 20.0)
        np.testing.assert_array_equal(M.toarray(), before_M)
        np.testing.assert_array_equal(F, before_F)
        np.testing.assert_array_equal(matrix.toarray(), [[1, 0, 0], [-1, 4, -1], [0, 0, 1]])
        np.testing.assert_array_equal(rhs, [10.0, 2.0, 20.0])

    @staticmethod
    def tiny_lcp():
        return (
            sp.csr_matrix([[2.0, -1.0], [-1.0, 2.0]]),
            np.array([0.0, 1.0]),
            np.array([1.0, 0.0]),
        )

    def test_tiny_lcp_policy_psor_and_residual_norm(self):
        M, F, g = self.tiny_lcp()
        expected = np.array([1.0, 1.0])
        policy, policy_iters, policy_res = policy_iteration(M, F, g, g.copy(), tol=1e-12)
        projected, sweeps, psor_res = psor(M, F, g, g.copy(), tol=1e-12, check_every=1)
        np.testing.assert_allclose(policy, expected, rtol=0.0, atol=1e-11)
        np.testing.assert_allclose(projected, expected, rtol=0.0, atol=1e-11)
        self.assertGreaterEqual(policy_iters, 0)
        self.assertGreaterEqual(sweeps, 0)
        self.assertLessEqual(policy_res, 1e-12)
        self.assertLessEqual(psor_res, 1e-12)
        self.assertIsInstance(complementarity_residual(M, policy, F, g), float)
        self.assertEqual(complementarity_residual(M, expected, F, g), 0.0)
        self.assertEqual(complementarity_residual(M, g, F, g), 2.0)

    def test_iteration_caps_raise_instead_of_returning_unconverged_values(self):
        # The first policy solve releases the second node, then the first.
        M = sp.csr_matrix([[2.0, -1.0], [-1.0, 2.0]])
        F, g = np.array([1.5, 2.0]), np.array([1.0, 0.0])
        with self.assertRaises(RuntimeError):
            policy_iteration(M, F, g, g.copy(), tol=1e-14, maxit=1)
        solution, _, residual = policy_iteration(M, F, g, g.copy(), tol=1e-12)
        np.testing.assert_allclose(solution, [5.0 / 3.0, 11.0 / 6.0], atol=1e-12)
        self.assertLessEqual(residual, 1e-12)
        M, F, g = self.tiny_lcp()
        with self.assertRaises(RuntimeError):
            psor(M, F, g, g.copy(), tol=1e-14, max_sweeps=1, check_every=1)

    def test_policy_accepts_integer_obstacle_without_truncating_values(self):
        M = sp.csr_matrix([[2.0, -1.0], [-1.0, 2.0]])
        F, g = np.array([1.5, 2.0]), np.array([1, 0])
        V, _, residual = policy_iteration(M, F, g, g, tol=1e-12)
        np.testing.assert_allclose(V, [5.0 / 3.0, 11.0 / 6.0], atol=1e-12)
        self.assertLessEqual(residual, 1e-12)

    def test_policy_solves_a_long_zero_payoff_tail_without_nodewise_release(self):
        # A PDE/obstacle tie at zero must release the whole continuation tail.
        # Selecting exercise on ties instead requires hundreds of policy solves.
        size = 513
        M = sp.diags(
            [-np.ones(size - 1), 2.0 * np.ones(size), -np.ones(size - 1)],
            [-1, 0, 1], format="csr",
        )
        F, g = np.zeros(size), np.zeros(size)
        g[0] = 1.0
        solution, iterations, residual = policy_iteration(
            M, F, g, g.copy(), tol=1e-12, maxit=4,
        )
        expected = 1.0 - np.arange(size) / size
        np.testing.assert_allclose(solution, expected, rtol=0.0, atol=1e-10)
        self.assertLessEqual(iterations, 2)
        self.assertLessEqual(residual, 1e-12)


class PricingTests(unittest.TestCase):
    def setUp(self):
        self.market = Market(S0=100.0, K=100.0, r=0.05, q=0.0, sigma=0.2, T=1.0)

    def test_cn_and_be_prices_bounds_and_american_premium(self):
        for scheme in ("CN", "BE"):
            with self.subTest(scheme=scheme):
                V, S, history, iterations, residual = solve_lcp(
                    self.market, 200.0, 100, 40, scheme=scheme, n_rannacher=2,
                )
                european, grid = solve_european_linear(
                    self.market, 200.0, 100, 40, scheme=scheme, n_rannacher=2,
                )
                np.testing.assert_array_equal(S, grid)
                self.assertEqual(len(history), 40)
                self.assertTrue(np.all(np.isfinite(V)))
                self.assertTrue(np.all(V >= np.maximum(100.0 - S, 0.0) - 1e-9))
                self.assertLessEqual(float(V.max()), 100.0 + 1e-9)
                self.assertAlmostEqual(float(V[0]), 100.0, delta=1e-10)
                self.assertAlmostEqual(float(V[-1]), 0.0, delta=1e-10)
                price = float(np.interp(100.0, S, V))
                self.assertGreater(price, 5.5)
                self.assertLess(price, 6.7)
                self.assertGreaterEqual(price, float(np.interp(100.0, grid, european)) - 1e-3)
                self.assertGreaterEqual(iterations, 0)
                self.assertLessEqual(residual, 1e-8)

    def test_european_pde_matches_closed_form(self):
        for scheme in ("CN", "BE", "TRBDF2"):
            with self.subTest(scheme=scheme):
                V, S = solve_european_linear(self.market, 400.0, 200, 80, scheme=scheme)
                exact = european_put(S, 100.0, 0.05, 0.0, 0.2, 1.0)
                self.assertLess(abs(float(np.interp(100.0, S, V)) - 5.573526022256971), 0.05)
                smooth = (S >= 30.0) & (S <= 180.0)
                self.assertLess(float(np.max(np.abs(V[smooth] - exact[smooth]))), 0.06)

    def test_american_pde_matches_fresh_binomial_reference(self):
        V, S, *_ = solve_lcp(self.market, 400.0, 200, 80)
        reference = binomial_american_put(100.0, 100.0, 0.05, 0.0, 0.2, 1.0, 400)
        self.assertAlmostEqual(float(np.interp(100.0, S, V)), reference, delta=0.08)

    def test_trbdf2_has_finite_values_and_small_complementarity_residual(self):
        V, S, history, iterations, residual = solve_trbdf2(self.market, 200.0, 100, 40)
        self.assertTrue(np.all(np.isfinite(V)))
        self.assertEqual(len(V), 101)
        self.assertEqual(len(history), 40)
        self.assertGreaterEqual(iterations, 0)
        self.assertLessEqual(residual, 1e-8)
        self.assertTrue(all(row["residual"] <= 1e-8 for row in history))
        self.assertTrue(np.all(V >= np.maximum(100.0 - S, 0.0) - 1e-9))
        self.assertAlmostEqual(float(np.interp(100.0, S, V)), 6.09, delta=0.15)

    def test_pricing_psor_matches_policy_and_monitor_can_be_disabled(self):
        policy, S, *_ = solve_lcp(self.market, 200.0, 40, 10, monitor=False)
        projected, grid, history, _, residual = solve_lcp(
            self.market, 200.0, 40, 10, solver="psor", monitor=False,
        )
        np.testing.assert_array_equal(S, grid)
        np.testing.assert_allclose(projected, policy, rtol=0.0, atol=1e-7)
        self.assertEqual(history, [])
        self.assertLessEqual(residual, 1e-8)

    def test_increasing_penalty_reduces_violation_and_distance_to_lcp(self):
        args = (self.market, 200.0, 100, 40)
        startup = dict(scheme="CN", n_rannacher=2)
        exact, S, *_ = solve_lcp(*args, **startup)
        low, low_grid, low_violation, _ = solve_penalty(*args, penalty=1e2, **startup)
        high, high_grid, high_violation, _ = solve_penalty(*args, penalty=1e5, **startup)
        np.testing.assert_array_equal(S, low_grid)
        np.testing.assert_array_equal(S, high_grid)
        self.assertGreater(low_violation, 1e-8)
        self.assertLess(high_violation, low_violation)
        self.assertLess(high_violation, 1e-3)
        self.assertLess(float(np.max(np.abs(high - exact))), float(np.max(np.abs(low - exact))))
        self.assertAlmostEqual(low_violation, float(np.maximum(100.0 - S - low, 0.0).max()))
        self.assertAlmostEqual(high_violation, float(np.maximum(100.0 - S - high, 0.0).max()))

    def test_domain_sweep_keeps_h_fixed(self):
        with patch("american_lcp.experiments.solve_lcp", wraps=solve_lcp) as solve:
            rows = experiments.stress_smax_sweep(
                self.market, smax_values=(200.0, 400.0), h=2.0, n_steps=20,
            )
        self.assertEqual(len(rows), 2)
        self.assertEqual([entry.kwargs["N"] for entry in solve.call_args_list], [100, 200])
        self.assertEqual([entry.kwargs["n_steps"] for entry in solve.call_args_list], [20, 20])
        for row, Smax in zip(rows, (200.0, 400.0)):
            self.assertEqual(row["Smax"], Smax)
            self.assertTrue(np.isfinite(row["value"]))
            self.assertAlmostEqual(row["value"], 6.09, delta=0.2)


if __name__ == "__main__":
    unittest.main()
