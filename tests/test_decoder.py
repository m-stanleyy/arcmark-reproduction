"""Unit and integration tests for ArcMark's batched decoder.

Run with:
    uv run python -m unittest discover -s tests -p "test_decoder.py" -v

The CPU tests require no LLM or CUDA installation. GPU tests are skipped
when CuPy or a usable CUDA device is unavailable.
"""
import itertools
import math
import sys
import unittest
from unittest.mock import patch

import numpy as np

from arcmark_reproduction.backend import select_backend
from arcmark_reproduction.decoder import (
    estimate_codeword_angles,
    gen_candidate_message_batch,
    construct_candidate_codewords,
    compute_distances,
    decode_message,
)
from arcmark_reproduction.encoder import encode_message


TWO_PI = 2 * np.pi
ANGLE_TOL = 1e-12
SCORE_TOL = 1e-10


def bits(i, k):
    """Independent MSB-first binary conversion."""
    return np.array([int(b) for b in format(i, f"0{k}b")], dtype=np.uint8)


def reference_symbols(message, G, p):
    """Exact Python integer oracle, independent of the batched decoder."""
    return [
        sum(int(b) * int(g) for b, g in zip(message, column)) % p
        for column in zip(*G)
    ]


def reference_angles(message, G, p, phi):
    return np.array(
        [((c / p) * TWO_PI + phi) % TWO_PI
         for c in reference_symbols(message, G, p)],
        dtype=np.float64,
    )


def reference_score(predicted, received):
    """Circular distance using an independent scalar trigonometric formula."""
    return math.fsum(
        abs(math.atan2(math.sin(float(a) - float(b)),
                       math.cos(float(a) - float(b))))
        for a, b in zip(predicted, received)
    )


def exhaustive_oracle(received, G, p, phi):
    """Small-k reference search, deliberately not vectorized."""
    k = len(G)
    scored = [
        (reference_score(reference_angles(m, G, p, phi), received), i)
        for i in range(2**k)
        for m in [bits(i, k)]
    ]
    score, i = min(scored)
    return bits(i, k), score


def assert_angles_close(actual, expected, atol=ANGLE_TOL):
    """Compare circular coordinates, including equivalent 0 and 2pi."""
    actual = np.asarray(actual)
    expected = np.asarray(expected)
    np.testing.assert_equal(actual.shape, expected.shape)
    delta = (actual - expected + np.pi) % TWO_PI - np.pi
    np.testing.assert_allclose(delta, 0.0, atol=atol, rtol=0)


class TestEstimateCodewordAngles(unittest.TestCase):
    def test_known_answer_with_wraparound(self):
        # rho = [1, 6, 0, 7] -> [pi/4, 3pi/2, 0, 7pi/4].
        # Rotations subtract [pi, pi/2, 3pi/2, 0].
        rho = np.array([1, 6, 0, 7], dtype=np.int64)
        v = np.array([2, 1, 3, 0], dtype=np.int64)
        actual = estimate_codeword_angles(rho, v, 8, 4)
        expected = np.pi / 4 * np.array([5, 4, 2, 7])
        assert_angles_close(actual, expected)
        self.assertEqual(actual.dtype, np.dtype(np.float64))

    def test_zero_rotations(self):
        rho = np.arange(8, dtype=np.int64)
        v = np.zeros(8, dtype=np.int64)
        assert_angles_close(
            estimate_codeword_angles(rho, v, 8, 4),
            np.arange(8) * np.pi / 4,
        )

    def test_rotation_cancels_observation(self):
        rho = np.arange(8, dtype=np.int64)
        actual = estimate_codeword_angles(rho, rho.copy(), 8, 8)
        np.testing.assert_allclose(actual, 0, atol=ANGLE_TOL, rtol=0)

    def test_single_token_and_rotation(self):
        actual = estimate_codeword_angles(
            np.array([0]), np.array([0]), 1, 1
        )
        self.assertEqual(actual.shape, (1,))
        self.assertEqual(actual[0], 0.0)

    def test_vectorized_matches_scalar_reference(self):
        rng = np.random.default_rng(42)
        N, r, n = 128_000, 64, 500
        rho = rng.integers(0, N, size=n, dtype=np.int64)
        v = rng.integers(0, r, size=n, dtype=np.int64)
        expected = np.array([
            (TWO_PI * (int(i) / N - int(j) / r)) % TWO_PI
            for i, j in zip(rho, v)
        ])
        actual = estimate_codeword_angles(rho, v, N, r)
        self.assertEqual(actual.shape, (n,))
        self.assertTrue(np.all(np.isfinite(actual)))
        assert_angles_close(actual, expected)

    def test_input_not_modified(self):
        rho = np.array([1, 6, 0, 7])
        v = np.array([2, 1, 3, 0])
        rho_copy, v_copy = rho.copy(), v.copy()
        estimate_codeword_angles(rho, v, 8, 4)
        np.testing.assert_array_equal(rho, rho_copy)
        np.testing.assert_array_equal(v, v_copy)


class TestCandidateMessages(unittest.TestCase):
    def test_known_batch(self):
        expected = np.array(
            [[0, 1, 0], [0, 1, 1], [1, 0, 0], [1, 0, 1]],
            dtype=np.uint8,
        )
        actual = gen_candidate_message_batch(2, 6, 3)
        np.testing.assert_array_equal(actual, expected)
        self.assertEqual(actual.dtype, np.dtype(np.uint8))

    def test_full_message_space(self):
        for k in (1, 4, 8):
            with self.subTest(k=k):
                expected = np.array(
                    list(itertools.product((0, 1), repeat=k)),
                    dtype=np.uint8,
                )
                actual = gen_candidate_message_batch(0, 2**k, k)
                np.testing.assert_array_equal(actual, expected)
                self.assertEqual(np.unique(actual, axis=0).shape[0], 2**k)

    def test_batch_partition_including_partial_final_batch(self):
        k, batch_size = 5, 7
        parts = [
            gen_candidate_message_batch(start, min(start + batch_size, 2**k), k)
            for start in range(0, 2**k, batch_size)
        ]
        self.assertEqual(parts[-1].shape, (4, k))
        np.testing.assert_array_equal(
            np.concatenate(parts),
            gen_candidate_message_batch(0, 2**k, k),
        )

    def test_single_message_batch(self):
        np.testing.assert_array_equal(
            gen_candidate_message_batch(7, 8, 3),
            np.array([[1, 1, 1]], dtype=np.uint8),
        )

    def test_high_bit_indices(self):
        for k in (32, 63):
            with self.subTest(k=k):
                start = 2**k - 3
                expected = np.stack([bits(i, k) for i in range(start, 2**k)])
                np.testing.assert_array_equal(
                    gen_candidate_message_batch(start, 2**k, k),
                    expected,
                )

    def test_arbitrary_precision_candidate_indices(self):
        # Exercise the Python fallback without enumerating 2**65 messages.
        k = 65
        start = 2**64 + 3
        expected = np.stack([bits(i, k) for i in range(start, start + 3)])
        np.testing.assert_array_equal(
            gen_candidate_message_batch(start, start + 3, k),
            expected,
        )


class TestConstructCandidateCodewords(unittest.TestCase):
    def test_known_answer_non_power_of_two_modulus(self):
        M = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=np.uint8)
        G = np.array([[3, 6, 1, 4, 2], [2, 5, 4, 1, 6]], dtype=np.int64)
        expected_symbols = np.array([
            [0, 0, 0, 0, 0],
            [2, 5, 4, 1, 6],
            [3, 6, 1, 4, 2],
            [5, 4, 5, 5, 1],
        ])
        actual = construct_candidate_codewords(M, G, 7, 0.0)
        self.assertEqual(actual.shape, (4, 5))
        self.assertEqual(actual.dtype, np.dtype(np.float64))
        assert_angles_close(actual, expected_symbols * TWO_PI / 7)

    def test_phase_offset_and_wraparound(self):
        M = np.array([[0], [1]], dtype=np.uint8)
        G = np.array([[3, 1]], dtype=np.int64)
        actual = construct_candidate_codewords(M, G, 4, 3 * np.pi / 2)
        expected = np.array([[3 * np.pi / 2, 3 * np.pi / 2], [np.pi, 0]])
        assert_angles_close(actual, expected)

    def test_against_existing_encoder(self):
        # Compare Equation (10) to the existing scalar encoder with v=0.
        rng = np.random.default_rng(123)
        k, n, p, phi = 6, 13, 19, -0.4
        G = rng.integers(0, p, size=(k, n), dtype=np.int64)
        M = gen_candidate_message_batch(0, 2**k, k)
        expected = np.empty((len(M), n))
        for i, m in enumerate(M):
            for t in range(n):
                _, expected[i, t] = encode_message(
                    m=m, G_t=tuple(map(int, G[:, t])),
                    v=0, p=p, r=64, phi=phi,
                )
        assert_angles_close(
            construct_candidate_codewords(M, G, p, phi),
            expected,
        )

    def test_int64_safe_four_byte_codewords(self):
        k, n, p = 32, 17, 2**32
        rng = np.random.default_rng(12)
        G = rng.integers(0, p, size=(k, n), dtype=np.int64)
        M = np.stack([
            bits(0, k), bits(2**32 - 1, k), bits(0x12345678, k)
        ])
        expected = np.stack([reference_angles(m, G, p, 0.2) for m in M])
        assert_angles_close(
            construct_candidate_codewords(M, G, p, 0.2), expected
        )

    def test_arbitrary_precision_codewords(self):
        p = 2**2048 + 13
        G = np.array([
            [p - 1, p // 4, p // 3],
            [p - 2, p // 2, p // 5],
            [p // 2, p - 3, p // 7],
        ], dtype=object)
        M = gen_candidate_message_batch(0, 8, 3)
        expected = np.stack([reference_angles(m, G, p, -0.2) for m in M])
        actual = construct_candidate_codewords(M, G, p, -0.2)
        self.assertTrue(np.all(np.isfinite(actual)))
        assert_angles_close(actual, expected)

    def test_single_candidate_single_token_shape(self):
        actual = construct_candidate_codewords(
            np.array([[1]], dtype=np.uint8),
            np.array([[3]], dtype=np.int64), 4, 0.0,
        )
        self.assertEqual(actual.shape, (1, 1))
        assert_angles_close(actual, [[3 * np.pi / 2]])


class TestComputeDistances(unittest.TestCase):
    def test_known_scores(self):
        C_hat = np.array([0, np.pi / 2, np.pi])
        C_ang = np.array([
            [0, np.pi / 2, np.pi],
            [np.pi, 3 * np.pi / 2, 0],
            [3 * np.pi / 2, 0, np.pi],
        ])
        expected = np.array([0, 3 * np.pi, np.pi])
        actual = compute_distances(C_ang, C_hat)
        np.testing.assert_allclose(actual, expected, atol=SCORE_TOL, rtol=0)
        self.assertEqual(actual.shape, (3,))
        self.assertEqual(actual.dtype, np.dtype(np.float64))

    def test_wraparound_and_independent_score_oracle(self):
        rng = np.random.default_rng(20)
        C_ang = rng.uniform(0, TWO_PI, (31, 20))
        C_hat = rng.uniform(0, TWO_PI, 20)
        expected = np.array([reference_score(row, C_hat) for row in C_ang])
        actual = compute_distances(C_ang, C_hat)
        np.testing.assert_allclose(actual, expected, atol=SCORE_TOL, rtol=0)
        self.assertTrue(np.all(actual >= 0))
        self.assertTrue(np.all(actual <= C_hat.size * np.pi + SCORE_TOL))

    def test_single_candidate_and_token(self):
        actual = compute_distances(
            np.array([[7 * np.pi / 4]]), np.array([np.pi / 4])
        )
        self.assertEqual(actual.shape, (1,))
        self.assertAlmostEqual(actual[0], np.pi / 2, delta=ANGLE_TOL)


class TestDecodeMessage(unittest.TestCase):
    def setUp(self):
        # Distinct codewords: the first three columns distinguish all 3 bits.
        self.G = np.array([
            [3, 0, 0, 6, 2],
            [0, 3, 0, 5, 4],
            [0, 0, 3, 4, 6],
        ], dtype=np.int64)
        self.p, self.phi = 7, 0.25
        self.m = np.array([1, 1, 1], dtype=np.uint8)
        self.C_hat = reference_angles(self.m, self.G, self.p, self.phi)

    def decode(self, **kwargs):
        params = dict(C_hat=self.C_hat, G=self.G, p=self.p,
                      phi=self.phi, batch_size=3, device="cpu")
        params.update(kwargs)
        return decode_message(**params)

    def test_noiseless_recovery_last_partial_batch(self):
        # 8 candidates in batches of 3; true message 111 is in the last batch.
        m, score = self.decode()
        np.testing.assert_array_equal(m, self.m)
        self.assertEqual(m.dtype, np.dtype(np.uint8))
        self.assertIsInstance(score, float)
        self.assertAlmostEqual(score, 0.0, delta=SCORE_TOL)

    def test_every_small_message(self):
        for i in range(8):
            with self.subTest(i=i):
                expected = bits(i, 3)
                observed = reference_angles(expected, self.G, self.p, self.phi)
                actual, score = self.decode(C_hat=observed)
                np.testing.assert_array_equal(actual, expected)
                self.assertAlmostEqual(score, 0.0, delta=SCORE_TOL)

    def test_noisy_recovery_and_reference_oracle(self):
        noise = np.array([0.17, -0.15, 0.12, -0.2, 0.13])
        received = (self.C_hat + noise) % TWO_PI
        expected_m, expected_score = exhaustive_oracle(
            received, self.G, self.p, self.phi
        )
        actual, score = self.decode(C_hat=received)
        np.testing.assert_array_equal(expected_m, self.m)
        np.testing.assert_array_equal(actual, expected_m)
        self.assertAlmostEqual(score, expected_score, delta=SCORE_TOL)
        self.assertGreater(score, 0.0)

    def test_random_observations_against_exhaustive_oracle(self):
        rng = np.random.default_rng(9)
        k, n, p, phi = 5, 11, 17, -0.13
        for i in range(4):
            with self.subTest(case=i):
                G = rng.integers(0, p, size=(k, n), dtype=np.int64)
                received = rng.uniform(0, TWO_PI, n)
                expected_m, expected_score = exhaustive_oracle(received, G, p, phi)
                m, score = self.decode(C_hat=received, G=G, p=p, phi=phi)
                np.testing.assert_array_equal(m, expected_m)
                self.assertAlmostEqual(score, expected_score, delta=SCORE_TOL)

    def test_batch_size_independence(self):
        received = (self.C_hat + 0.04) % TWO_PI
        expected, expected_score = self.decode(C_hat=received, batch_size=8)
        for batch_size in (1, 2, 3, 5, 8, 50):
            with self.subTest(batch_size=batch_size):
                m, score = self.decode(C_hat=received, batch_size=batch_size)
                np.testing.assert_array_equal(m, expected)
                self.assertAlmostEqual(score, expected_score, delta=SCORE_TOL)

    def test_tie_breaks_to_first_candidate(self):
        # All messages produce the same codeword, including across batches.
        G = np.zeros((3, 5), dtype=np.int64)
        received = np.full(5, 0.5)
        for batch_size in (1, 3, 8):
            with self.subTest(batch_size=batch_size):
                m, score = self.decode(C_hat=received, G=G, phi=0.0,
                                       batch_size=batch_size)
                np.testing.assert_array_equal(m, np.zeros(3, dtype=np.uint8))
                self.assertAlmostEqual(score, 2.5, delta=SCORE_TOL)

    def test_cpu_overflow_fallback(self):
        # Entries fit int64, but their sum for 111 does not.
        # Use a non-power-of-two modulus so overflow cannot harmlessly wrap.
        p = 5 * 2**60
        g = p - p // 5
        G = [
            [p // 3, 0, 0, g],
            [0, p // 3, 0, g],
            [0, 0, p // 3, g],
        ]
        self.assertGreater(3 * g, np.iinfo(np.int64).max)
        received = reference_angles(self.m, G, p, 0.0)
        m, score = self.decode(C_hat=received, G=G, p=p, phi=0.0)
        np.testing.assert_array_equal(m, self.m)
        self.assertAlmostEqual(score, 0.0, delta=SCORE_TOL)

    def test_arbitrary_precision_cpu_and_auto_fallback(self):
        p = 2**2048 + 13
        G = [
            [p // 3, 0, 0, p - p // 5],
            [0, p // 3, 0, p - p // 5],
            [0, 0, p // 3, p - p // 5],
        ]
        received = reference_angles(self.m, G, p, 0.125)
        for device in ("cpu", "auto"):
            with self.subTest(device=device):
                m, score = self.decode(C_hat=received, G=G, p=p,
                                       phi=0.125, device=device)
                np.testing.assert_array_equal(m, self.m)
                self.assertAlmostEqual(score, 0.0, delta=SCORE_TOL)

    def test_input_not_modified(self):
        original_G = self.G.copy()
        original_C = self.C_hat.copy()
        self.decode()
        np.testing.assert_array_equal(self.G, original_G)
        np.testing.assert_array_equal(self.C_hat, original_C)

    def test_encoder_decoder_noiseless_lattice(self):
        # Construct real token positions on a discrete circle with exact
        # representability: N is divisible by both p and r.
        N, p, r = 56, 7, 4
        phi = TWO_PI / N
        rng = np.random.default_rng(11)
        v = rng.integers(0, r, size=self.G.shape[1], dtype=np.int64)
        observed_indices = []
        for t, rotation in enumerate(v):
            column = tuple(map(int, self.G[:, t]))
            c, z = encode_message(self.m, column, int(rotation), p, r, phi)
            # Independent integer position of the target.
            rho = (c * (N // p) + int(rotation) * (N // r) + 1) % N
            # Use nonidentity permutations and extract pi_t(x_t).
            pi_t = rng.permutation(N)
            x_t = int(np.flatnonzero(pi_t == rho)[0])
            observed_indices.append(pi_t[x_t])
            assert_angles_close([TWO_PI * rho / N], [z])
        recovered = estimate_codeword_angles(
            np.array(observed_indices, dtype=np.int64), v, N, r
        )
        assert_angles_close(recovered, reference_angles(self.m, self.G, p, phi))
        m, score = self.decode(C_hat=recovered, p=p, phi=phi)
        np.testing.assert_array_equal(m, self.m)
        self.assertAlmostEqual(score, 0.0, delta=SCORE_TOL)

    def test_reject_invalid_modulus(self):
        for p in (0, -2):
            with self.subTest(p=p), self.assertRaises(ValueError):
                self.decode(p=p)
        with self.assertRaises(TypeError):
            self.decode(p=2.5)

    def test_reject_invalid_batch_size(self):
        for batch_size in (0, -1):
            with self.subTest(batch_size=batch_size), self.assertRaises(ValueError):
                self.decode(batch_size=batch_size)
        with self.assertRaises(TypeError):
            self.decode(batch_size=1.5)

    def test_reject_nonfinite_phase(self):
        for phi in (np.nan, np.inf, -np.inf):
            with self.subTest(phi=phi), self.assertRaises(ValueError):
                self.decode(phi=phi)

    def test_reject_invalid_generator_shape(self):
        for G in (np.zeros(5), np.empty((0, 5)), np.empty((3, 0))):
            with self.subTest(shape=G.shape), self.assertRaises(ValueError):
                self.decode(G=G)

    def test_reject_out_of_range_generator_entries(self):
        for invalid in (-1, self.p):
            G = self.G.copy()
            G[0, 0] = invalid
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                self.decode(G=G)

    def test_reject_noninteger_generator_entries(self):
        G = self.G.astype(np.float64)
        G[0, 0] = 0.5
        with self.assertRaises(TypeError):
            self.decode(G=G)

    def test_reject_received_angle_shape(self):
        for received in (np.zeros(4), self.C_hat[None, :]):
            with self.subTest(shape=received.shape), self.assertRaises(ValueError):
                self.decode(C_hat=received)

    def test_reject_nonfinite_and_out_of_range_angles(self):
        for invalid in (np.nan, np.inf, -np.inf, -0.1, TWO_PI):
            received = self.C_hat.copy()
            received[0] = invalid
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                self.decode(C_hat=received)


class TestBackendSelection(unittest.TestCase):
    def test_cpu_selection(self):
        self.assertIs(select_backend("cpu"), np)

    def test_invalid_device(self):
        with self.assertRaises(ValueError):
            select_backend("invalid")

    def test_auto_when_cupy_not_installed(self):
        with patch.dict(sys.modules, {"cupy": None}):
            self.assertIs(select_backend("auto"), np)

    def test_explicit_cuda_when_cupy_not_installed(self):
        with patch.dict(sys.modules, {"cupy": None}):
            with self.assertRaises(RuntimeError):
                select_backend("cuda")

    def test_auto_incompatible_gpu_precision(self):
        self.assertIs(select_backend("auto", gpu_compatible=False), np)

    def test_explicit_cuda_incompatible_precision(self):
        with self.assertRaises(ValueError):
            select_backend("cuda", gpu_compatible=False)

    def test_decode_auto_falls_back_when_cupy_unavailable(self):
        G = np.eye(3, dtype=np.int64)
        expected = np.array([1, 0, 1], dtype=np.uint8)
        received = reference_angles(expected, G, 3, 0.0)
        with patch.dict(sys.modules, {"cupy": None}):
            m, score = decode_message(received, G, 3, 0.0, device="auto")
        np.testing.assert_array_equal(m, expected)
        self.assertAlmostEqual(score, 0.0, delta=SCORE_TOL)


class TestCUDADecoder(unittest.TestCase):
    """Run only when the optional GPU backend is usable."""

    @classmethod
    def setUpClass(cls):
        try:
            import cupy as cp
            if not cp.is_available():
                raise unittest.SkipTest("No usable CUDA device.")
        except (ImportError, RuntimeError) as exc:
            raise unittest.SkipTest(f"CuPy/CUDA unavailable: {exc}") from exc
        cls.cp = cp

    def test_cuda_selected(self):
        self.assertIs(select_backend("cuda"), self.cp)
        self.assertIs(select_backend("auto"), self.cp)

    def test_candidate_batch_matches_cpu(self):
        cp = self.cp
        for k, start in ((8, 123), (32, 2**32 - 17), (63, 2**63 - 17)):
            with self.subTest(k=k):
                stop = min(start + 17, 2**k)
                actual = gen_candidate_message_batch(start, stop, k, xp=cp)
                self.assertIsInstance(actual, cp.ndarray)
                self.assertEqual(actual.dtype, cp.dtype(cp.uint8))
                np.testing.assert_array_equal(
                    cp.asnumpy(actual), gen_candidate_message_batch(start, stop, k)
                )

    def test_fp64_gemm_four_byte_codewords(self):
        # Large symbol values and dense all-ones row: accumulation exceeds
        # FP32 precision. Only a small batch is needed, not 2**32 messages.
        cp = self.cp
        k, p, n = 32, 2**32, 23
        rng = np.random.default_rng(42)
        G = rng.integers(0, p, size=(k, n), dtype=np.int64)
        G[:, 0] = p - 1
        M = np.stack([
            bits(0, k), bits(1, k), bits(2**32 - 1, k), bits(0xABCDEF01, k)
        ])
        M_gpu = cp.asarray(M)
        G_gpu = cp.asarray(G, dtype=cp.float64)
        # Verify integer codewords exactly before angle conversion.
        C_gpu = (M_gpu.astype(cp.float64) @ G_gpu).astype(cp.int64) % p
        expected_symbols = np.array(
            [reference_symbols(m, G, p) for m in M], dtype=np.int64
        )
        np.testing.assert_array_equal(cp.asnumpy(C_gpu), expected_symbols)
        # Verify the actual angular-codeword helper as well.
        actual = construct_candidate_codewords(M_gpu, G_gpu, p, 0.2, xp=cp)
        expected = construct_candidate_codewords(M, G, p, 0.2)
        assert_angles_close(cp.asnumpy(actual), expected)

    def test_distance_scores_match_cpu(self):
        cp = self.cp
        rng = np.random.default_rng(6)
        C_ang = rng.uniform(0, TWO_PI, size=(73, 41))
        C_hat = rng.uniform(0, TWO_PI, size=41)
        actual = compute_distances(cp.asarray(C_ang), cp.asarray(C_hat), xp=cp)
        expected = compute_distances(C_ang, C_hat)
        np.testing.assert_allclose(
            cp.asnumpy(actual), expected, atol=SCORE_TOL, rtol=0
        )

    def test_end_to_end_cuda_matches_cpu(self):
        rng = np.random.default_rng(2)
        k, n, p, phi = 8, 31, 257, 0.23
        G = rng.integers(0, p, size=(k, n), dtype=np.int64)
        original = bits(211, k)
        received = (reference_angles(original, G, p, phi)
                    + rng.uniform(-0.05, 0.05, n)) % TWO_PI
        expected, expected_score = decode_message(
            received, G, p, phi, batch_size=31, device="cpu"
        )
        actual, score = decode_message(
            received, G, p, phi, batch_size=31, device="cuda"
        )
        np.testing.assert_array_equal(expected, original)
        np.testing.assert_array_equal(actual, expected)
        self.assertIsInstance(actual, np.ndarray)
        self.assertEqual(actual.dtype, np.dtype(np.uint8))
        self.assertIsInstance(score, float)
        self.assertAlmostEqual(score, expected_score, delta=SCORE_TOL)

    def test_cuda_tie_breaks_to_first_candidate(self):
        m, score = decode_message(
            np.full(5, 0.5), np.zeros((3, 5), dtype=np.int64),
            7, 0.0, batch_size=3, device="cuda",
        )
        np.testing.assert_array_equal(m, np.zeros(3, dtype=np.uint8))
        self.assertAlmostEqual(score, 2.5, delta=SCORE_TOL)


if __name__ == "__main__":
    unittest.main()