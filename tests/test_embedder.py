import unittest
from unittest.mock import patch

import numpy as np
import ot

from arcmark_reproduction.embedder import (
    angular_dist,
    construct_cost_matrix,
    solve_OT,
    embed_message,
)

TWO_PI = 2 * np.pi


class TestSolveOT(unittest.TestCase):

    TOL = 1e-8
    REG = 0.05

    def assert_valid_transport(self, T, a, b):
        """Verify the feasibility of a transport plan."""

        self.assertIsInstance(T, np.ndarray)
        self.assertEqual(T.dtype, np.dtype(np.float64))
        self.assertEqual(T.shape, (len(a), len(b)))

        # Numerical validity.
        self.assertTrue(np.all(np.isfinite(T)))
        self.assertTrue(np.all(T >= 0))

        # Total probability mass.
        self.assertAlmostEqual(
            T.sum(), 1.0, delta=self.TOL
        )

        # Marginal residuals in L1 norm.
        row_error = np.linalg.norm(
            T.sum(axis=1) - a, ord=1
        )
        col_error = np.linalg.norm(
            T.sum(axis=0) - b, ord=1
        )

        self.assertLessEqual(
            row_error,
            self.TOL,
            f"Row marginal residual: {row_error:.3e}",
        )

        self.assertLessEqual(
            col_error,
            self.TOL,
            f"Column marginal residual: {col_error:.3e}",
        )

    def test_basic_transport(self):
        a = np.array([0.6, 0.3, 0.1])
        b = np.array([0.5, 0.5])

        M = np.array([
            [0.1, 1.5],
            [0.5, 0.7],
            [1.5, 0.1],
        ])

        T = solve_OT(a, b, M)

        self.assert_valid_transport(T, a, b)

    def test_zero_cost_matrix(self):
        a = np.array([0.5, 0.3, 0.2])
        b = np.full(4, 0.25)

        M = np.zeros((3, 4), dtype=np.float64)

        T = solve_OT(a, b, M)

        self.assert_valid_transport(T, a, b)

        # Maximum-entropy coupling.
        expected = np.outer(a, b)

        np.testing.assert_allclose(
            T, expected,
            atol=self.TOL,
            rtol=0,
        )

    def test_analytical_solution(self):
        a = np.array([0.5, 0.5])
        b = np.array([0.5, 0.5])

        cost = 0.2

        M = np.array([
            [0.0, cost],
            [cost, 0.0],
        ])

        T = solve_OT(a, b, M)

        self.assert_valid_transport(T, a, b)

        # Analytical entropy-regularized solution.
        w = np.exp(-cost / self.REG)

        diagonal = 0.5 / (1.0 + w)
        off_diagonal = 0.5 * w / (1.0 + w)

        expected = np.array([
            [diagonal, off_diagonal],
            [off_diagonal, diagonal],
        ])

        np.testing.assert_allclose(
            T, expected,
            atol=self.TOL,
            rtol=0,
        )

    def test_single_source_token(self):
        a = np.array([1.0])
        b = np.full(64, 1.0 / 64)

        M = np.linspace(0, np.pi, 64)[None, :]

        T = solve_OT(a, b, M)

        self.assert_valid_transport(T, a, b)

        np.testing.assert_allclose(
            T, b[None, :],
            atol=self.TOL,
            rtol=0,
        )

    def test_single_target(self):
        a = np.array([0.6, 0.3, 0.1])
        b = np.array([1.0])

        M = np.array([
            [0.1],
            [1.0],
            [2.0],
        ])

        T = solve_OT(a, b, M)

        self.assert_valid_transport(T, a, b)

        np.testing.assert_allclose(
            T, a[:, None],
            atol=self.TOL,
            rtol=0,
        )

    def test_extremely_skewed_distribution(self):
        a = np.array([
            1.0,
            1e-30,
            1e-150,
            1e-300,
        ])
        a /= a.sum()

        b = np.full(64, 1.0 / 64)

        rng = np.random.default_rng(42)
        M = rng.uniform(0, np.pi, size=(4, 64))

        T = solve_OT(a, b, M)

        self.assert_valid_transport(T, a, b)

        # Relative error check for tiny source probabilities.
        np.testing.assert_allclose(
            T.sum(axis=1),
            a,
            atol=0,
            rtol=1e-8,
        )

    def test_extreme_cost_matrix(self):
        a = np.array([0.5, 0.5])
        b = np.array([0.5, 0.5])

        M = np.array([
            [0.0, 1000.0],
            [1000.0, 0.0],
        ])

        T = solve_OT(a, b, M)

        self.assert_valid_transport(T, a, b)

        expected = np.diag(a)

        np.testing.assert_allclose(
            T, expected,
            atol=self.TOL,
            rtol=0,
        )

    def test_arcmark_dimensions(self):
        """Representative top-50 ArcMark transport problem."""

        rng = np.random.default_rng(0)

        K = 50
        r = 64

        a = rng.dirichlet(np.ones(K))
        b = np.full(r, 1.0 / r)

        theta = rng.uniform(0, 2 * np.pi, K)
        z = (0.37 + 2 * np.pi * np.arange(r) / r) % (
            2 * np.pi
        )

        delta = np.abs(theta[:, None] - z[None, :])
        M = np.minimum(delta, 2 * np.pi - delta)

        T = solve_OT(a, b, M)

        self.assert_valid_transport(T, a, b)

    def test_determinism(self):
        a = np.array([0.6, 0.3, 0.1])
        b = np.array([0.5, 0.5])

        M = np.array([
            [0.1, 1.5],
            [0.5, 0.7],
            [1.5, 0.1],
        ])

        T_1 = solve_OT(a, b, M)
        T_2 = solve_OT(a, b, M)

        np.testing.assert_array_equal(T_1, T_2)

    def test_transport_cost(self):
        a = np.array([0.6, 0.3, 0.1])
        b = np.array([0.5, 0.5])

        M = np.array([
            [0.1, 1.5],
            [0.5, 0.7],
            [1.5, 0.1],
        ])

        T = solve_OT(a, b, M)

        self.assert_valid_transport(T, a, b)

        # Unregularized optimal transport reference.
        T_exact = ot.emd(a, b, M)

        # Independent coupling reference.
        T_independent = np.outer(a, b)

        cost_sinkhorn = np.sum(T * M)
        cost_exact = np.sum(T_exact * M)
        cost_independent = np.sum(T_independent * M)

        self.assertGreaterEqual(
            cost_sinkhorn + self.TOL,
            cost_exact,
        )

        self.assertLess(
            cost_sinkhorn,
            cost_independent,
        )

class TestAngularDist(unittest.TestCase):

    TOL = 1e-12

    def test_identical_angles(self):
        angles = np.array([0, np.pi / 2, np.pi, 3 * np.pi / 2])

        np.testing.assert_allclose(
            angular_dist(angles, angles),
            np.zeros_like(angles),
            atol=self.TOL,
            rtol=0,
        )

    def test_scalar_distance(self):
        self.assertAlmostEqual(
            angular_dist(0, np.pi / 2),
            np.pi / 2,
            delta=self.TOL,
        )

    def test_antipodal_angles(self):
        self.assertAlmostEqual(
            angular_dist(0, np.pi),
            np.pi,
            delta=self.TOL,
        )

    def test_wraparound(self):
        theta_1 = np.pi / 6
        theta_2 = 11 * np.pi / 6

        self.assertAlmostEqual(
            angular_dist(theta_1, theta_2),
            np.pi / 3,
            delta=self.TOL,
        )

    def test_symmetry(self):
        rng = np.random.default_rng(42)

        a = rng.uniform(0, TWO_PI, 1000)
        b = rng.uniform(0, TWO_PI, 1000)

        np.testing.assert_allclose(
            angular_dist(a, b),
            angular_dist(b, a),
            atol=self.TOL,
            rtol=0,
        )

    def test_distance_bounds(self):
        rng = np.random.default_rng(42)

        a = rng.uniform(0, TWO_PI, 1000)
        b = rng.uniform(0, TWO_PI, 1000)

        d = angular_dist(a, b)

        self.assertTrue(np.all(d >= 0))
        self.assertTrue(np.all(d <= np.pi))

    def test_arraylike_inputs(self):
        a = [0, np.pi / 2, np.pi]
        b = (np.pi, np.pi / 2, 0)

        expected = np.array([np.pi, 0, np.pi])

        np.testing.assert_allclose(
            angular_dist(a, b),
            expected,
            atol=self.TOL,
            rtol=0,
        )

    def test_dtype_conversion(self):
        a = np.array([0, 1, 2], dtype=np.uint8)
        b = np.array([2, 1, 0], dtype=np.uint8)

        d = angular_dist(a, b)

        self.assertEqual(d.dtype, np.dtype(np.float64))

        np.testing.assert_allclose(
            d,
            np.array([2.0, 0.0, 2.0]),
            atol=self.TOL,
            rtol=0,
        )

    def test_scalar_array_broadcasting(self):
        angles = np.array([
            0,
            np.pi / 2,
            np.pi,
            3 * np.pi / 2,
        ])

        expected = np.array([
            0,
            np.pi / 2,
            np.pi,
            np.pi / 2,
        ])

        np.testing.assert_allclose(
            angular_dist(angles, 0),
            expected,
            atol=self.TOL,
            rtol=0,
        )

    def test_pairwise_broadcasting(self):
        theta = np.array([0, np.pi / 2, np.pi])
        z = np.array([0, 3 * np.pi / 2])

        d = angular_dist(
            theta[:, None],
            z[None, :],
        )

        expected = np.array([
            [0,         np.pi / 2],
            [np.pi / 2, np.pi],
            [np.pi,     np.pi / 2],
        ])

        self.assertEqual(d.shape, (3, 2))

        np.testing.assert_allclose(
            d,
            expected,
            atol=self.TOL,
            rtol=0,
        )

class TestConstructCostMatrix(unittest.TestCase):

    TOL = 1e-12

    def test_shape_and_dtype(self):
        M = construct_cost_matrix(
            C_t=3,
            pi_t_nonzero=np.array([2, 5, 9], dtype=np.int64),
            N=16,
            p=8,
            r=64,
            phi=0.0,
        )

        self.assertEqual(M.shape, (3, 64))
        self.assertEqual(M.dtype, np.dtype(np.float64))

    def test_cost_bounds(self):
        rng = np.random.default_rng(42)

        N = 100
        pi_t = rng.permutation(N)

        M = construct_cost_matrix(
            C_t=7,
            pi_t_nonzero=pi_t,
            N=N,
            p=16,
            r=64,
            phi=0.3,
        )

        self.assertTrue(np.all(np.isfinite(M)))
        self.assertTrue(np.all(M >= 0))
        self.assertTrue(np.all(M <= np.pi))

    def test_identity_permutation(self):
        M = construct_cost_matrix(
            C_t=0,
            pi_t_nonzero=np.arange(4, dtype=np.int64),
            N=4,
            p=4,
            r=4,
            phi=0.0,
        )

        expected = (np.pi / 2) * np.array([
            [0, 1, 2, 1],
            [1, 0, 1, 2],
            [2, 1, 0, 1],
            [1, 2, 1, 0],
        ])

        np.testing.assert_allclose(
            M,
            expected,
            atol=self.TOL,
            rtol=0,
        )

    def test_known_answer(self):
        M = construct_cost_matrix(
            C_t=1,
            pi_t_nonzero=np.array([6, 1, 4], dtype=np.int64),
            N=8,
            p=8,
            r=4,
            phi=np.pi / 4,
        )

        expected = (np.pi / 4) * np.array([
            [4, 2, 0, 2],
            [1, 3, 3, 1],
            [2, 0, 2, 4],
        ])

        np.testing.assert_allclose(
            M,
            expected,
            atol=self.TOL,
            rtol=0,
        )

    def test_permutation_mapping(self):
        N = 8

        pi_t = np.array(
            [5, 3, 7, 1, 0, 6, 2, 4],
            dtype=np.int64,
        )

        M_identity = construct_cost_matrix(
            3, np.arange(N), N, 16, 8, 0.2,
        )

        M_permuted = construct_cost_matrix(
            3, pi_t, N, 16, 8, 0.2,
        )

        np.testing.assert_allclose(
            M_permuted,
            M_identity[pi_t],
            atol=self.TOL,
            rtol=0,
        )

    def test_support_reduction(self):
        rng = np.random.default_rng(42)

        N = 100
        pi_t = rng.permutation(N)

        nonzero_indices = np.array([1, 7, 23, 49, 98])

        M_full = construct_cost_matrix(
            5, pi_t, N, 16, 64, 0.1,
        )

        M_reduced = construct_cost_matrix(
            5,
            pi_t[nonzero_indices],
            N,
            16,
            64,
            0.1,
        )

        self.assertEqual(M_reduced.shape, (5, 64))

        np.testing.assert_allclose(
            M_reduced,
            M_full[nonzero_indices],
            atol=self.TOL,
            rtol=0,
        )

    def test_phi_periodicity(self):
        pi_t = np.arange(16)

        M_1 = construct_cost_matrix(
            3, pi_t, 16, 8, 4, 0.3,
        )

        M_2 = construct_cost_matrix(
            3, pi_t, 16, 8, 4, 0.3 + TWO_PI,
        )

        np.testing.assert_allclose(
            M_1,
            M_2,
            atol=self.TOL,
            rtol=0,
        )

    def test_single_token_single_rotation(self):
        M = construct_cost_matrix(
            C_t=0,
            pi_t_nonzero=np.array([0], dtype=np.int64),
            N=1,
            p=2,
            r=1,
            phi=0.0,
        )

        self.assertEqual(M.shape, (1, 1))
        self.assertAlmostEqual(M[0, 0], 0.0, delta=self.TOL)

    def test_arbitrary_precision_codeword(self):
        p = 2**2048
        C_t = p // 4

        M_large = construct_cost_matrix(
            C_t, np.arange(8), 8, p, 4, 0.0,
        )

        M_small = construct_cost_matrix(
            1, np.arange(8), 8, 4, 4, 0.0,
        )

        np.testing.assert_allclose(
            M_large,
            M_small,
            atol=self.TOL,
            rtol=0,
        )

class TestSolveOTValidation(unittest.TestCase):

    def setUp(self):
        self.a = np.array([0.5, 0.5])
        self.b = np.array([0.5, 0.5])

        self.M = np.array([
            [0.0, 1.0],
            [1.0, 0.0],
        ])

    def test_reject_nan_transport(self):
        T_invalid = np.array([
            [np.nan, 0.0],
            [0.0, 0.5],
        ])

        with patch(
            "arcmark_reproduction.embedder.ot.sinkhorn",
            return_value=T_invalid,
        ):
            with self.assertRaisesRegex(RuntimeError, "nonfinite"):
                solve_OT(self.a, self.b, self.M)

    def test_reject_infinite_transport(self):
        T_invalid = np.array([
            [np.inf, 0.0],
            [0.0, 0.5],
        ])

        with patch(
            "arcmark_reproduction.embedder.ot.sinkhorn",
            return_value=T_invalid,
        ):
            with self.assertRaisesRegex(RuntimeError, "nonfinite"):
                solve_OT(self.a, self.b, self.M)

    def test_reject_negative_transport(self):
        # Correct marginals, but invalid negative probabilities.
        T_invalid = np.array([
            [0.6, -0.1],
            [-0.1, 0.6],
        ])

        with patch(
            "arcmark_reproduction.embedder.ot.sinkhorn",
            return_value=T_invalid,
        ):
            with self.assertRaisesRegex(RuntimeError, "negative"):
                solve_OT(self.a, self.b, self.M)

    def test_reject_incorrect_row_marginal(self):
        # Column marginal is correct; row marginal is incorrect.
        T_invalid = np.array([
            [0.3, 0.3],
            [0.2, 0.2],
        ])

        with patch(
            "arcmark_reproduction.embedder.ot.sinkhorn",
            return_value=T_invalid,
        ):
            with self.assertRaisesRegex(
                RuntimeError, "marginal constraints"
            ):
                solve_OT(self.a, self.b, self.M)

    def test_reject_incorrect_column_marginal(self):
        # Row marginal is correct; column marginal is incorrect.
        T_invalid = np.array([
            [0.3, 0.2],
            [0.3, 0.2],
        ])

        with patch(
            "arcmark_reproduction.embedder.ot.sinkhorn",
            return_value=T_invalid,
        ):
            with self.assertRaisesRegex(
                RuntimeError, "marginal constraints"
            ):
                solve_OT(self.a, self.b, self.M)

    def test_accept_small_marginal_residual(self):
        eps = 2e-9

        T_valid = np.array([
            [0.25 + eps, 0.25 - eps],
            [0.25,       0.25],
        ])

        with patch(
            "arcmark_reproduction.embedder.ot.sinkhorn",
            return_value=T_valid,
        ):
            T = solve_OT(self.a, self.b, self.M)

        np.testing.assert_array_equal(T, T_valid)

class TestEmbedMessage(unittest.TestCase):

    TOL = 1e-12
    DISTORTION_TOL = 2.1e-8

    def setUp(self):
        self.Q = np.array([
            0.0, 0.5, 0.0, 0.3,
            0.0, 0.2, 0.0, 0.0,
        ])

        self.pi_t = np.array([
            2, 6, 5, 1, 4, 0, 3, 7,
        ], dtype=np.int64)

        self.C_t = 3
        self.p = 11
        self.r = 7
        self.phi = -0.3
        self.v_t = 2

    def embed(self, **overrides):
        """Call embed_message with default test parameters."""

        kwargs = {
            "Q_X_t": self.Q,
            "C_t": self.C_t,
            "v_t": self.v_t,
            "pi_t": self.pi_t,
            "p": self.p,
            "r": self.r,
            "phi": self.phi,
        }

        kwargs.update(overrides)

        return embed_message(**kwargs)

    def assert_valid_distribution(self, Q, N):
        self.assertIsInstance(Q, np.ndarray)
        self.assertEqual(Q.shape, (N,))
        self.assertEqual(Q.dtype, np.dtype(np.float64))

        self.assertTrue(np.all(np.isfinite(Q)))
        self.assertTrue(np.all(Q >= 0))

        self.assertAlmostEqual(
            Q.sum(), 1.0, delta=self.TOL,
        )

    def test_output_distribution(self):
        Q_wm = self.embed()

        self.assert_valid_distribution(Q_wm, len(self.Q))

    def test_support_preservation(self):
        Q_wm = self.embed()

        # Watermarking must never introduce probability mass
        # outside the original support.
        np.testing.assert_array_equal(
            Q_wm[self.Q == 0],
            np.zeros(np.count_nonzero(self.Q == 0)),
        )

    def test_determinism(self):
        Q_1 = self.embed()
        Q_2 = self.embed()

        np.testing.assert_array_equal(Q_1, Q_2)

    def test_input_not_modified(self):
        Q_original = self.Q.copy()
        pi_original = self.pi_t.copy()

        self.embed()

        np.testing.assert_array_equal(self.Q, Q_original)
        np.testing.assert_array_equal(self.pi_t, pi_original)

    def test_one_hot_distribution(self):
        Q = np.zeros(len(self.Q))
        Q[4] = 1.0

        for v in range(self.r):
            with self.subTest(v=v):
                Q_wm = self.embed(
                    Q_X_t=Q,
                    v_t=v,
                )

                np.testing.assert_allclose(
                    Q_wm,
                    Q,
                    atol=self.TOL,
                    rtol=0,
                )

    def test_single_rotation(self):
        Q_wm = self.embed(r=1, v_t=0)

        np.testing.assert_allclose(
            Q_wm,
            self.Q,
            atol=self.TOL,
            rtol=0,
        )

    def test_analytical_embedding(self):
        Q = np.array([0.5, 0.5])
        pi_t = np.array([1, 0], dtype=np.int64)

        # Symmetric angular cost matrix with a 0.2
        # difference between high and low costs.
        phi = np.pi / 2 - 0.1

        w = np.exp(-0.2 / 0.05)

        expected_0 = np.array([
            w / (1 + w),
            1 / (1 + w),
        ])

        expected_1 = expected_0[::-1]

        for v, expected in enumerate([expected_0, expected_1]):
            with self.subTest(v=v):
                Q_wm = embed_message(
                    Q_X_t=Q,
                    C_t=0,
                    v_t=v,
                    pi_t=pi_t,
                    p=2,
                    r=2,
                    phi=phi,
                )

                np.testing.assert_allclose(
                    Q_wm,
                    expected,
                    atol=1e-8,
                    rtol=0,
                )

    def test_conditional_normalization(self):
        Q = np.array([0.0, 0.6, 0.0, 0.4])
        pi_t = np.array([2, 3, 0, 1], dtype=np.int64)

        eps = 2e-9

        # Valid row marginal and small column residual.
        T = np.array([
            [0.4,       0.2],
            [0.1 + eps, 0.3 - eps],
        ])

        with patch(
            "arcmark_reproduction.embedder.ot.sinkhorn",
            return_value=T,
        ):
            Q_wm = embed_message(
                Q_X_t=Q,
                C_t=0,
                v_t=0,
                pi_t=pi_t,
                p=2,
                r=2,
                phi=0.0,
            )

        expected = np.zeros(4)
        expected[[1, 3]] = T[:, 0] / T[:, 0].sum()

        self.assert_valid_distribution(Q_wm, 4)

        np.testing.assert_allclose(
            Q_wm,
            expected,
            atol=1e-14,
            rtol=0,
        )

    def test_sparse_solver_inputs(self):
        Q = np.array([
            0, 0.6, 0, 0.4, 0, 0, 0, 0,
        ], dtype=np.float64)

        pi_t = np.array([
            2, 6, 4, 1, 0, 3, 5, 7,
        ], dtype=np.int64)

        T = np.array([
            [0.4, 0.2],
            [0.1, 0.3],
        ])

        with patch(
            "arcmark_reproduction.embedder.ot.sinkhorn",
            return_value=T,
        ) as mock_solver:
            Q_wm = embed_message(
                Q_X_t=Q,
                C_t=1,
                v_t=1,
                pi_t=pi_t,
                p=8,
                r=2,
                phi=np.pi / 4,
            )

        mock_solver.assert_called_once()

        args = mock_solver.call_args.kwargs

        np.testing.assert_array_equal(
            args["a"],
            np.array([0.6, 0.4]),
        )

        np.testing.assert_array_equal(
            args["b"],
            np.array([0.5, 0.5]),
        )

        expected_M = (np.pi / 4) * np.array([
            [4, 0],
            [1, 3],
        ])

        np.testing.assert_allclose(
            args["M"],
            expected_M,
            atol=self.TOL,
            rtol=0,
        )

        np.testing.assert_allclose(
            Q_wm,
            np.array([0, 0.4, 0, 0.6, 0, 0, 0, 0]),
            atol=self.TOL,
            rtol=0,
        )

    def test_reject_nonfinite_probabilities(self):
        for value in [np.nan, np.inf, -np.inf]:
            with self.subTest(value=value):
                Q = self.Q.copy()
                Q[0] = value

                with self.assertRaisesRegex(ValueError, "finite"):
                    self.embed(Q_X_t=Q)

    def test_reject_negative_probabilities(self):
        Q = self.Q.copy()

        # Keep the total probability mass equal to one.
        Q[0] = -0.1
        Q[1] += 0.1

        with self.assertRaisesRegex(ValueError, "nonnegative"):
            self.embed(Q_X_t=Q)

    def test_reject_incorrect_probability_mass(self):
        for scale in [0.0, 0.5, 2.0]:
            with self.subTest(scale=scale):
                with self.assertRaisesRegex(ValueError, "sum to one"):
                    self.embed(Q_X_t=self.Q * scale)

    def test_reject_incorrect_shape(self):
        invalid_distributions = [
            np.array([0.5, 0.5]),
            self.Q.reshape(2, 4),
        ]

        for Q in invalid_distributions:
            with self.subTest(shape=Q.shape):
                with self.assertRaisesRegex(ValueError, "vocabulary"):
                    self.embed(Q_X_t=Q)

    def test_reject_invalid_rotation(self):
        for v in [-1, self.r, self.r + 1]:
            with self.subTest(v=v):
                with self.assertRaisesRegex(
                    ValueError, "Rotation index"
                ):
                    self.embed(v_t=v)

    def test_propagate_solver_failure(self):
        with patch(
            "arcmark_reproduction.embedder.solve_OT",
            side_effect=RuntimeError("OT convergence failure"),
        ):
            with self.assertRaisesRegex(RuntimeError, "convergence"):
                self.embed()

    def test_distortion_free_embedding(self):
        Q_all = np.stack([
            self.embed(v_t=v)
            for v in range(self.r)
        ])

        for Q_wm in Q_all:
            self.assert_valid_distribution(
                Q_wm, len(self.Q),
            )

        Q_reconstructed = Q_all.mean(axis=0)

        error = np.linalg.norm(
            Q_reconstructed - self.Q, ord=1,
        )

        self.assertLessEqual(
            error,
            self.DISTORTION_TOL,
            f"Distortion-free residual: {error:.3e}",
        )

    def test_distortion_free_multiple_configurations(self):
        cases = [
            # Dense distribution, non-power-of-two p.
            (
                np.array([0.6, 0.3, 0.1]),
                np.array([2, 0, 1]),
                1, 5, 4, 0.2,
            ),

            # Highly skewed sparse distribution.
            (
                np.array([0.999, 0.0009, 0.0001, 0.0]),
                np.array([3, 1, 0, 2]),
                0, 8, 8, 0.4,
            ),

            # Arbitrary-precision encoding parameters.
            (
                np.array([0.5, 0.5]),
                np.array([1, 0]),
                2**128 - 1, 2**128, 2, 0.0,
            ),

            # Single possible rotation.
            (
                np.array([0.2, 0.3, 0.5]),
                np.array([1, 2, 0]),
                1, 3, 1, 0.0,
            ),
        ]

        for Q, pi_t, C_t, p, r, phi in cases:
            with self.subTest(N=len(Q), p=p, r=r):
                Q_all = np.stack([
                    embed_message(
                        Q, C_t, v, pi_t, p, r, phi,
                    )
                    for v in range(r)
                ])

                for Q_wm in Q_all:
                    self.assert_valid_distribution(
                        Q_wm, len(Q),
                    )

                    np.testing.assert_array_equal(
                        Q_wm[Q == 0],
                        np.zeros(np.count_nonzero(Q == 0)),
                    )

                Q_reconstructed = Q_all.mean(axis=0)

                error = np.linalg.norm(
                    Q_reconstructed - Q, ord=1,
                )

                self.assertLessEqual(
                    error,
                    self.DISTORTION_TOL,
                    f"Distortion-free residual: {error:.3e}",
                )

    def test_distortion_free_top50(self):
        """Representative sparse ArcMark embedding problem."""

        rng = np.random.default_rng(6)

        N = 128
        K = 50
        r = 64
        p = 17
        C_t = 13
        phi = 0.17

        active_indices = rng.choice(
            N, size=K, replace=False,
        )

        Q = np.zeros(N, dtype=np.float64)
        Q[active_indices] = rng.dirichlet(np.ones(K))

        pi_t = rng.permutation(N)

        Q_all = np.stack([
            embed_message(
                Q, C_t, v, pi_t, p, r, phi,
            )
            for v in range(r)
        ])

        self.assertEqual(Q_all.shape, (r, N))

        for Q_wm in Q_all:
            self.assert_valid_distribution(Q_wm, N)

            np.testing.assert_array_equal(
                Q_wm[Q == 0],
                np.zeros(N - K),
            )

        Q_reconstructed = Q_all.mean(axis=0)

        error = np.linalg.norm(
            Q_reconstructed - Q, ord=1,
        )

        self.assertLessEqual(
            error,
            self.DISTORTION_TOL,
            f"Distortion-free residual: {error:.3e}",
        )


if __name__ == "__main__":
    unittest.main()