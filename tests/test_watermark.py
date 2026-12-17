"""Integration tests for the model-independent public API."""
import unittest
from unittest.mock import patch

import numpy as np

from arcmark_reproduction.config import ArcMarkConfig
from arcmark_reproduction.side_info import generate_side_info
from arcmark_reproduction.watermark import ArcMark

MODULE = "arcmark_reproduction.watermark"


def context_text(ids):
    # An unambiguous toy tokenizer for reproducible context hashes.
    return "|".join(map(str, ids))


class TestArcMark(unittest.TestCase):
    def setUp(self):
        self.config = ArcMarkConfig(
            message_bits=8, p=256, r=8, phi=0.0,
            context_width=3, device="cpu", decoder_batch_size=17,
        )
        self.key = 42
        self.arc = ArcMark(self.config, self.key)
        self.message = np.array([0, 1, 0, 0, 0, 0, 0, 1], dtype=np.uint8)

    def test_message_representation(self):
        for value in ("A", b"A", self.message, self.message.tolist()):
            with self.subTest(value=value):
                actual = self.arc.prepare_message(value)
                np.testing.assert_array_equal(actual, self.message)
                self.assertEqual(actual.dtype, np.uint8)

    def test_message_copy(self):
        result = self.arc.prepare_message(self.message)
        result[:] = 0
        self.assertEqual(self.message.sum(), 2)

    def test_invalid_messages(self):
        for value in ("", "AB", "é", [0]*7, [0]*7+[2], [[0]*8]):
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.arc.prepare_message(value)

    def test_invalid_key(self):
        for key in (-1, 2**31):
            with self.subTest(key=key), self.assertRaises(ValueError):
                ArcMark(self.config, key)

    def test_watermark_step_wiring(self):
        q = np.array([0.2, 0.3, 0.0, 0.5])
        G_t, v_t, pi_t = generate_side_info(
            self.key, ("context",), 8, 256, 8, 4
        )
        expected_c = sum(int(b)*int(g) for b, g in zip(self.message, G_t)) % 256
        result = np.array([0.0, 0.5, 0.0, 0.5])
        with patch(MODULE + ".embed_message", return_value=result) as embed:
            actual = self.arc.watermark_step(q, "context", "A")
        args = embed.call_args.args
        np.testing.assert_array_equal(args[0], q)
        self.assertEqual(args[1], expected_c)
        self.assertEqual(args[2], v_t)
        np.testing.assert_array_equal(args[3], pi_t)
        self.assertEqual(args[4:], (256, 8, 0.0))
        np.testing.assert_array_equal(actual, result)

    def test_real_embedding_single_supported_token(self):
        q = np.array([0.0, 1.0, 0.0, 0.0])
        actual = self.arc.watermark_step(q, "context", "A")
        np.testing.assert_allclose(actual, q, atol=1e-12)

    def ideal_tokens(self, prompt, n=32):
        """Generate exact channel-angle observations without OT or an LLM."""
        N = 256
        generated = []
        for _ in range(n):
            context = (prompt + generated)[-self.config.context_width:]
            G, v, pi = generate_side_info(
                self.key, (context_text(context),), 8, 256, 8, N
            )
            C = sum(int(b)*int(g) for b, g in zip(self.message, G)) % 256
            position = (C + v * (N // 8)) % N
            token = int(np.flatnonzero(pi == position)[0])
            generated.append(token)
        return generated

    def test_decode_with_prompt(self):
        prompt = [13, 25, 19, 4]
        recovered, score = self.arc.decode_tokens(
            self.ideal_tokens(prompt), vocab_size=256,
            decode_context=context_text, prompt_ids=prompt,
        )
        np.testing.assert_array_equal(recovered, self.message)
        self.assertAlmostEqual(score, 0.0, places=10)

    def test_decode_without_prompt(self):
        recovered, score = self.arc.decode_tokens(
            self.ideal_tokens([13, 25, 19, 4]), vocab_size=256,
            decode_context=context_text,
        )
        np.testing.assert_array_equal(recovered, self.message)
        self.assertAlmostEqual(score, 0.0, places=10)

    def test_decode_known_empty_prompt(self):
        recovered, score = self.arc.decode_tokens(
            self.ideal_tokens([]), vocab_size=256,
            decode_context=context_text, prompt_ids=[],
        )
        np.testing.assert_array_equal(recovered, self.message)
        self.assertAlmostEqual(score, 0.0, places=10)

    def test_insufficient_observations(self):
        with self.assertRaises(ValueError):
            self.arc.decode_tokens(
                [1, 2, 3], vocab_size=256, decode_context=context_text
            )

    def test_invalid_token_id(self):
        with self.assertRaises(ValueError):
            self.arc.decode_tokens(
                [256], vocab_size=256, decode_context=context_text, prompt_ids=[]
            )


if __name__ == "__main__":
    unittest.main()