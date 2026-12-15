import unittest
from collections import Counter
from itertools import permutations

import numpy as np

from arcmark_reproduction.side_info import (
    generate_key,
    generate_seeds,
    sample_column,
    sample_rotation,
    sample_permutation,
    generate_side_info,
)


class TestGenerateKey(unittest.TestCase):

    def test_determinism(self):
        self.assertEqual(generate_key(42), generate_key(42))

    def test_key_range(self):
        for seed in range(100):
            with self.subTest(seed=seed):
                key = generate_key(seed)

                self.assertGreaterEqual(key, 0)
                self.assertLess(key, 2**31)

    def test_return_type(self):
        self.assertIsInstance(generate_key(42), int)

    def test_invalid_seed(self):
        with self.assertRaises(ValueError):
            generate_key(-1)

    def test_prng_independence(self):
        key_1 = generate_key(42)

        for seed in range(100):
            generate_key(seed)

        key_2 = generate_key(42)

        self.assertEqual(key_1, key_2)


class TestGenerateSeeds(unittest.TestCase):

    def setUp(self):
        self.key = 123456
        self.tokens = ["Hello", " world", "!"]

    def test_determinism(self):
        self.assertEqual(
            generate_seeds(self.key, self.tokens),
            generate_seeds(self.key, self.tokens),
        )

    def test_domain_separation(self):
        seeds = generate_seeds(self.key, self.tokens)

        self.assertEqual(len(set(seeds)), 3)

    def test_context_sensitivity(self):
        seeds_1 = generate_seeds(self.key, self.tokens)
        seeds_2 = generate_seeds(
            self.key, ["Hello", " world", "?"]
        )

        for seed_1, seed_2 in zip(seeds_1, seeds_2):
            self.assertNotEqual(seed_1, seed_2)

    def test_key_sensitivity(self):
        seeds_1 = generate_seeds(self.key, self.tokens)
        seeds_2 = generate_seeds(self.key + 1, self.tokens)

        for seed_1, seed_2 in zip(seeds_1, seeds_2):
            self.assertNotEqual(seed_1, seed_2)

    def test_unicode_normalization(self):
        tokens_1 = ["caf\u00e9"]
        tokens_2 = ["cafe\u0301"]

        self.assertEqual(
            generate_seeds(self.key, tokens_1),
            generate_seeds(self.key, tokens_2),
        )

    def test_token_order_sensitivity(self):
        self.assertNotEqual(
            generate_seeds(self.key, self.tokens),
            generate_seeds(self.key, self.tokens[::-1]),
        )

    def test_seed_range(self):
        seeds = generate_seeds(self.key, self.tokens)

        for seed in seeds:
            self.assertGreaterEqual(seed, 0)
            self.assertLess(seed, 2**256)

    def test_return_type(self):
        seeds = generate_seeds(self.key, self.tokens)

        self.assertIsInstance(seeds, tuple)
        self.assertEqual(len(seeds), 3)

        for seed in seeds:
            self.assertIsInstance(seed, int)

    def test_empty_context(self):
        seeds = generate_seeds(self.key, [])

        self.assertEqual(len(seeds), 3)
        self.assertEqual(
            seeds,
            generate_seeds(self.key, []),
        )

    def test_invalid_key(self):
        for key in [-1, 2**31, 2**32]:
            with self.subTest(key=key):
                with self.assertRaises(ValueError):
                    generate_seeds(key, self.tokens)

    def test_key_boundaries(self):
        for key in [0, 2**31 - 1]:
            with self.subTest(key=key):
                seeds = generate_seeds(key, self.tokens)
                self.assertEqual(len(seeds), 3)

    def test_known_answer(self):
        expected = (
            0x3e036c6cd76a1c19629d97b6d4aac6fe8afb0f82658b65c08b201631249dabe7,
            0xf8faa28d9747955e43b9f275df4f67f4fbc6e898e3b39aa2bf4e2a5a10fa28e7,
            0x956471aa40fcef6e3d9c98b5eb2476292ba7ef632e80a14ff25f6e5681708137,
        )

        self.assertEqual(
            generate_seeds(self.key, self.tokens),
            expected,
        )

class TestSampleColumn(unittest.TestCase):

    def test_determinism(self):
        self.assertEqual(
            sample_column(42, 32, 256),
            sample_column(42, 32, 256),
        )

    def test_length(self):
        for k in [1, 8, 32, 128]:
            with self.subTest(k=k):
                G_t = sample_column(42, k, 256)
                self.assertEqual(len(G_t), k)

    def test_return_type(self):
        G_t = sample_column(42, 32, 256)

        self.assertIsInstance(G_t, tuple)

        for g in G_t:
            self.assertIsInstance(g, int)

    def test_range(self):
        for p in [1, 5, 64, 127, 2**32]:
            with self.subTest(p=p):
                G_t = sample_column(42, 128, p)

                for g in G_t:
                    self.assertGreaterEqual(g, 0)
                    self.assertLess(g, p)

    def test_arbitrary_precision(self):
        k = 128
        p = 2**128

        G_t = sample_column(42, k, p)

        self.assertEqual(len(G_t), k)

        for g in G_t:
            self.assertIsInstance(g, int)
            self.assertGreaterEqual(g, 0)
            self.assertLess(g, p)

        # Ensure values are not silently restricted to uint64.
        self.assertTrue(any(g >= 2**64 for g in G_t))

    def test_single_symbol_alphabet(self):
        G_t = sample_column(42, 32, 1)

        self.assertEqual(G_t, (0,) * 32)

    def test_prng_independence(self):
        G_1 = sample_column(42, 32, 256)

        sample_column(100, 128, 2**128)
        sample_column(200, 64, 128)

        G_2 = sample_column(42, 32, 256)

        self.assertEqual(G_1, G_2)

    def test_approximate_uniformity(self):
        for p in [5, 8]:
            with self.subTest(p=p):
                k = 100_000

                G_t = sample_column(42, k, p)
                counts = Counter(G_t)

                expected = k / p

                for symbol in range(p):
                    self.assertAlmostEqual(
                        counts[symbol] / expected,
                        1.0,
                        delta=0.05,
                    )

class TestSampleRotation(unittest.TestCase):

    def test_determinism(self):
        self.assertEqual(
            sample_rotation(42, 64),
            sample_rotation(42, 64),
        )

    def test_return_type(self):
        self.assertIsInstance(
            sample_rotation(42, 64),
            int,
        )

    def test_range(self):
        for r in [1, 5, 64, 256, 512]:
            for seed in range(100):
                with self.subTest(r=r, seed=seed):
                    v_t = sample_rotation(seed, r)

                    self.assertGreaterEqual(v_t, 0)
                    self.assertLess(v_t, r)

    def test_single_rotation(self):
        self.assertEqual(sample_rotation(42, 1), 0)

    def test_prng_independence(self):
        v_1 = sample_rotation(42, 64)

        sample_rotation(100, 128)
        sample_rotation(200, 256)

        v_2 = sample_rotation(42, 64)

        self.assertEqual(v_1, v_2)

    def test_approximate_uniformity(self):
        r = 7
        n_samples = 20_000

        samples = [
            sample_rotation(seed, r)
            for seed in range(n_samples)
        ]

        counts = Counter(samples)
        expected = n_samples / r

        for v in range(r):
            self.assertAlmostEqual(
                counts[v] / expected,
                1.0,
                delta=0.10,
            )

class TestSamplePermutation(unittest.TestCase):

    def test_determinism(self):
        np.testing.assert_array_equal(
            sample_permutation(42, 1000),
            sample_permutation(42, 1000),
        )

    def test_shape(self):
        for N in [1, 10, 100, 128_000]:
            with self.subTest(N=N):
                pi_t = sample_permutation(42, N)

                self.assertEqual(pi_t.shape, (N,))

    def test_return_type(self):
        pi_t = sample_permutation(42, 100)

        self.assertIsInstance(pi_t, np.ndarray)
        self.assertEqual(pi_t.dtype, np.dtype(np.int64))

    def test_valid_permutation(self):
        for N in [1, 10, 100, 128_000]:
            with self.subTest(N=N):
                pi_t = sample_permutation(42, N)

                np.testing.assert_array_equal(
                    np.sort(pi_t),
                    np.arange(N),
                )

    def test_single_token_vocabulary(self):
        np.testing.assert_array_equal(
            sample_permutation(42, 1),
            np.array([0], dtype=np.int64),
        )

    def test_prng_independence(self):
        pi_1 = sample_permutation(42, 1000)

        sample_permutation(100, 2000)
        sample_permutation(200, 3000)

        pi_2 = sample_permutation(42, 1000)

        np.testing.assert_array_equal(pi_1, pi_2)

    def test_approximate_uniformity(self):
        N = 3
        n_samples = 12_000

        possible_permutations = list(
            permutations(range(N))
        )

        samples = [
            tuple(sample_permutation(seed, N))
            for seed in range(n_samples)
        ]

        counts = Counter(samples)
        expected = n_samples / len(possible_permutations)

        for perm in possible_permutations:
            self.assertAlmostEqual(
                counts[perm] / expected,
                1.0,
                delta=0.10,
            )

class TestGenerateSideInfo(unittest.TestCase):

    def setUp(self):
        self.key = 123456
        self.tokens = ["Hello", " world", "!"]

        self.k = 32
        self.p = 2**32
        self.r = 64
        self.N = 1000

    def test_determinism(self):
        G_1, v_1, pi_1 = generate_side_info(
            self.key, self.tokens,
            self.k, self.p, self.r, self.N,
        )

        G_2, v_2, pi_2 = generate_side_info(
            self.key, self.tokens,
            self.k, self.p, self.r, self.N,
        )

        self.assertEqual(G_1, G_2)
        self.assertEqual(v_1, v_2)
        np.testing.assert_array_equal(pi_1, pi_2)

    def test_return_types(self):
        G_t, v_t, pi_t = generate_side_info(
            self.key, self.tokens,
            self.k, self.p, self.r, self.N,
        )

        self.assertIsInstance(G_t, tuple)
        self.assertIsInstance(v_t, int)
        self.assertIsInstance(pi_t, np.ndarray)

        self.assertEqual(len(G_t), self.k)
        self.assertEqual(pi_t.shape, (self.N,))
        self.assertEqual(pi_t.dtype, np.dtype(np.int64))

    def test_consistency_with_sampling_functions(self):
        S_G_t, S_v_t, S_pi_t = generate_seeds(
            self.key, self.tokens,
        )

        G_expected = sample_column(
            S_G_t, self.k, self.p,
        )

        v_expected = sample_rotation(
            S_v_t, self.r,
        )

        pi_expected = sample_permutation(
            S_pi_t, self.N,
        )

        G_t, v_t, pi_t = generate_side_info(
            self.key, self.tokens,
            self.k, self.p, self.r, self.N,
        )

        self.assertEqual(G_t, G_expected)
        self.assertEqual(v_t, v_expected)
        np.testing.assert_array_equal(pi_t, pi_expected)

    def test_generator_domain_independence(self):
        G_1, v_1, pi_1 = generate_side_info(
            self.key, self.tokens,
            self.k, self.p, self.r, self.N,
        )

        G_2, v_2, pi_2 = generate_side_info(
            self.key, self.tokens,
            self.k * 2, 2**128, self.r, self.N,
        )

        self.assertEqual(len(G_2), self.k * 2)

        # Changing generator parameters must not affect
        # rotation or permutation.
        self.assertEqual(v_1, v_2)
        np.testing.assert_array_equal(pi_1, pi_2)

    def test_rotation_domain_independence(self):
        G_1, v_1, pi_1 = generate_side_info(
            self.key, self.tokens,
            self.k, self.p, self.r, self.N,
        )

        G_2, v_2, pi_2 = generate_side_info(
            self.key, self.tokens,
            self.k, self.p, self.r * 2, self.N,
        )

        self.assertEqual(G_1, G_2)
        np.testing.assert_array_equal(pi_1, pi_2)

    def test_permutation_domain_independence(self):
        G_1, v_1, pi_1 = generate_side_info(
            self.key, self.tokens,
            self.k, self.p, self.r, self.N,
        )

        G_2, v_2, pi_2 = generate_side_info(
            self.key, self.tokens,
            self.k, self.p, self.r, self.N * 2,
        )

        self.assertEqual(G_1, G_2)
        self.assertEqual(v_1, v_2)
        self.assertEqual(pi_2.shape, (self.N * 2,))

    def test_arbitrary_precision(self):
        k = 128
        p = 2**128

        G_t, v_t, pi_t = generate_side_info(
            self.key, self.tokens,
            k, p, self.r, self.N,
        )

        self.assertEqual(len(G_t), k)

        for g in G_t:
            self.assertIsInstance(g, int)
            self.assertGreaterEqual(g, 0)
            self.assertLess(g, p)

        self.assertTrue(any(g >= 2**64 for g in G_t))

if __name__ == "__main__":
    unittest.main()