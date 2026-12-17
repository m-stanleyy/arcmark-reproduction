"""HF adapter tests. No model downloads or CUDA required."""
import importlib.util
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

HAS_HF = all(importlib.util.find_spec(name) is not None
             for name in ("torch", "transformers"))

if HAS_HF:
    import torch
    from arcmark_reproduction.hf import ArcMarkLogitsProcessor


@unittest.skipUnless(HAS_HF, "Install the HF optional dependencies.")
class TestHFIntegration(unittest.TestCase):
    def setUp(self):
        self.core = Mock()
        self.core.config = SimpleNamespace(context_width=2)
        self.core.prepare_message.return_value = np.array([1], dtype=np.uint8)
        self.core.watermark_step.side_effect = lambda q, context, m: q
        self.tokenizer = Mock()
        self.tokenizer.get_vocab.return_value = {"a": 0, "b": 1, "c": 2}
        self.tokenizer.decode.return_value = "context"
        self.processor = ArcMarkLogitsProcessor(
            self.core, self.tokenizer, [1], top_k=2, temperature=2.0
        )

    def test_pre_watermark_temperature_and_topk(self):
        scores = torch.tensor([[2.0, 1.0, 0.0, 100.0]])
        result = self.processor(torch.tensor([[0, 1, 2]]), scores)
        q = self.core.watermark_step.call_args.args[0]
        expected = np.exp([1.0, 0.5])
        expected /= expected.sum()
        np.testing.assert_allclose(q, [*expected, 0.0, 0.0], atol=1e-12)
        np.testing.assert_allclose(torch.softmax(result, -1).numpy()[0], q)
        self.assertEqual(result.shape, scores.shape)
        self.assertTrue(torch.isneginf(result[0, 2:]).all())
        self.tokenizer.decode.assert_called_once_with(
            [1, 2], skip_special_tokens=False, clean_up_tokenization_spaces=False
        )
        self.assertEqual(self.processor.vocab_size, 4)

    def test_return_watermarked_distribution_not_base_distribution(self):
        self.core.watermark_step.side_effect = None
        self.core.watermark_step.return_value = np.array([0.1, 0.9, 0.0, 0.0])
        result = self.processor(
            torch.tensor([[0, 1]]), torch.tensor([[1.0, 2.0, 0.0, 0.0]])
        )
        np.testing.assert_allclose(
            torch.softmax(result, -1).numpy()[0], [0.1, 0.9, 0.0, 0.0]
        )

    def test_reject_multiple_sequences(self):
        with self.assertRaises(ValueError):
            self.processor(torch.zeros((2, 3), dtype=torch.long), torch.zeros(2, 4))

    def test_no_supported_logits(self):
        with self.assertRaises(ValueError):
            self.processor(
                torch.tensor([[0, 1]]),
                torch.tensor([[-torch.inf, -torch.inf, -torch.inf, 0.0]]),
            )

    def test_decode_uses_model_vocabulary_size(self):
        self.processor(torch.tensor([[0, 1]]), torch.zeros((1, 4)))
        self.processor.decode([1, 2], prompt_ids=[0, 1])
        kwargs = self.core.decode_tokens.call_args.kwargs
        self.assertEqual(kwargs["vocab_size"], 4)
        self.assertEqual(kwargs["prompt_ids"], [0, 1])


if __name__ == "__main__":
    unittest.main()