"""Optional Hugging Face Transformers integration (single-sequence sampling)."""
from collections.abc import Sequence
import math
from operator import index

import numpy as np
import torch
from transformers import LogitsProcessor

from .watermark import ArcMark, Message


class ArcMarkLogitsProcessor(LogitsProcessor):
    """Embed immediately after the adapter's own temperature and top-k.

    Disable the equivalent sampling warpers in GenerationConfig. Do not place
    any other distribution-changing processor after this one.
    """

    def __init__(
        self,
        watermarker: ArcMark,
        tokenizer,
        message: Message,
        *,
        top_k: int = 50,
        temperature: float = 1.0,
    ) -> None:
        self.watermarker = watermarker
        self.tokenizer = tokenizer
        self.message = watermarker.prepare_message(message)
        self.top_k = index(top_k)
        self.temperature = float(temperature)
        if self.top_k < 0:
            raise ValueError("top_k must be nonnegative (0 disables it).")
        if not math.isfinite(self.temperature) or self.temperature <= 0:
            raise ValueError("temperature must be positive and finite.")
        self.vocab_size: int | None = None
        # Some models have output rows for which no tokenizer ID exists.
        self._valid_ids = set(tokenizer.get_vocab().values())
        self._valid_mask: torch.Tensor | None = None

    def decode_context(self, ids: Sequence[int]) -> str:
        return self.tokenizer.decode(
            list(ids),
            skip_special_tokens=False,
            clean_up_tokenization_spaces=False,
        )

    def __call__(
        self, input_ids: torch.LongTensor, scores: torch.FloatTensor
    ) -> torch.FloatTensor:
        if scores.ndim != 2 or scores.shape[0] != 1 or input_ids.shape[0] != 1:
            raise ValueError("ArcMark currently supports one sequence at a time.")
        N = scores.shape[-1]
        if self.vocab_size is not None and self.vocab_size != N:
            raise ValueError("Model vocabulary size changed during generation.")
        self.vocab_size = N

        logits = scores[0].to(dtype=torch.float64)
        if self._valid_mask is None or self._valid_mask.device != logits.device:
            valid = np.zeros(N, dtype=bool)
            valid[[i for i in self._valid_ids if 0 <= i < N]] = True
            self._valid_mask = torch.as_tensor(valid, device=logits.device)
        logits = logits.masked_fill(~self._valid_mask, -torch.inf)
        logits = logits / self.temperature

        if torch.isnan(logits).any() or torch.isposinf(logits).any():
            raise ValueError("Invalid sampling logits.")
        if self.top_k and self.top_k < N:
            values, indices = torch.topk(logits, self.top_k)
            filtered = torch.full_like(logits, -torch.inf)
            filtered.scatter_(0, indices, values)
            logits = filtered
        if not torch.isfinite(logits).any():
            raise ValueError("No token has positive sampling probability.")

        q = torch.softmax(logits, dim=-1).detach().cpu().numpy()
        h = self.watermarker.config.context_width
        context_ids = input_ids[0, -h:].tolist() if h else []
        q_wm = self.watermarker.watermark_step(
            q, self.decode_context(context_ids), self.message
        )
        # HF sampling applies softmax to these scores. log(0) = -inf,
        # keeping tokens outside the original support impossible to sample.
        return torch.as_tensor(
            q_wm, dtype=torch.float64, device=scores.device
        ).log().unsqueeze(0)

    def decode(
        self, generated_ids: Sequence[int], *, prompt_ids: Sequence[int] | None = None
    ) -> tuple[np.ndarray, float]:
        if self.vocab_size is None:
            raise RuntimeError("Run watermarked generation first.")
        return self.watermarker.decode_tokens(
            generated_ids,
            vocab_size=self.vocab_size,
            decode_context=self.decode_context,
            prompt_ids=prompt_ids,
        )