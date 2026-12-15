from arcmark_reproduction.encoder import encode_message
import numpy as np
import unittest

class TestEncoder(unittest.TestCase):

    def test_known_encoding(self):
        m = np.array([1, 0, 1, 1], dtype=np.uint8)
        G_t = [7, 12, 9, 14]

        C_t, z_t = encode_message(
            m=m,
            G_t=G_t,
            v=0,
            p=16,
            r=8,
            phi=0.0,
        )

        self.assertEqual(C_t, 14)
        self.assertAlmostEqual(z_t, 7 * np.pi / 4)

    def test_angular_wraparound(self):
        m = np.array([1, 0, 1, 1], dtype=np.uint8)
        G_t = [7, 12, 9, 14]

        C_t, z_t = encode_message(
            m=m,
            G_t=G_t,
            v=2,
            p=16,
            r=8,
            phi=np.pi / 8,
        )

        self.assertEqual(C_t, 14)
        self.assertAlmostEqual(z_t, 3 * np.pi / 8)

    def test_zero_message(self):
        m = np.zeros(4, dtype=np.uint8)
        G_t = [7, 12, 9, 14]

        C_t, z_t = encode_message(
            m=m,
            G_t=G_t,
            v=2,
            p=16,
            r=8,
            phi=0.0,
        )

        self.assertEqual(C_t, 0)
        self.assertAlmostEqual(z_t, np.pi / 2)

    def test_mismatched_lengths(self):
        m = np.ones(4, dtype=np.uint8)
        G_t = [1, 2, 3]

        with self.assertRaises(ValueError):
            encode_message(m, G_t, 0, 16, 8, 0.0)

    def test_arbitrary_precision_encoding(self):
        k = 128
        p = 2**k

        m = np.ones(k, dtype=np.uint8)
        G_t = [p - 1] * k

        C_t, z_t = encode_message(
            m=m,
            G_t=G_t,
            v=0,
            p=p,
            r=64,
            phi=0.0,
        )

        self.assertEqual(C_t, p - k)
        self.assertIsInstance(C_t, int)
        self.assertIsInstance(z_t, float)

if __name__ == '__main__':
    unittest.main()