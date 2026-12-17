from .config import ArcMarkConfig
import numpy as np
import numpy.typing as npt
from collections.abc import Callable, Sequence
from operator import index

from .encoder import encode_message
from .side_info import generate_side_info
from .embedder import embed_message
from .decoder import decode_message, estimate_codeword_angles

Message = str | bytes | npt.ArrayLike
ContextDecoder = Callable[[Sequence[int]], str]

class ArcMark:

    def __init__(self, config: ArcMarkConfig, key: int,) -> None:
        self.config = config
        if not 0 <= key < 2**31:
            raise ValueError("Key must be a 31-bit value.")
        self.key = key

    def prepare_message(self, m: Message) -> npt.NDArray[np.uint8]:
        ''' convert message to binary vector '''
        if isinstance(m, str):
            m = m.encode("utf-8")
        if isinstance(m, bytes):
            bits = np.unpackbits(np.frombuffer(m, dtype=np.uint8))
        else:
            bits = np.asarray(m)
            if bits.ndim != 1 or not np.all((bits == 0) | (bits == 1)):
                raise ValueError("Message must be a one-dimensional binary vector.")
            bits = bits.astype(np.uint8, copy=True)

        if bits.size != self.config.message_bits:
            raise ValueError(
                f"Expected {self.config.message_bits} message bits; got {bits.size}."
            )
        return bits
    
    def _gen_side_info(self, context_text: str, vocab_size: int):
        c = self.config
        return generate_side_info(self.key, (context_text,),
                                  c.message_bits, c.p, 
                                  c.r, vocab_size)
    
    def watermark_step(
            self,
            probabilities: npt.ArrayLike,
            context_text: str,
            m: Message
            ) -> npt.NDArray[np.float64]:
        ''' returns watermark next token dist '''
        c = self.config
        q = np.asarray(probabilities, dtype=np.float64)
        if q.ndim != 1 or q.size == 0:
            raise ValueError("Expect a non-empty 1D next token dist.")
        m = self.prepare_message(m)
        G_t, v_t, pi_t = self._gen_side_info(context_text, q.size)
        C_t, _ = encode_message(m, G_t, v_t, c.p, c.r, c.phi)
        return embed_message(q, C_t, v_t, pi_t, c.p, c.r, c.phi)

    def decode_tokens(
        self,
        token_ids: Sequence[int],
        *,
        vocab_size: int,
        decode_context: ContextDecoder,
        prompt_ids: Sequence[int] | None = None,
    ) -> tuple[npt.NDArray[np.uint8], float]:
        """Recover bits and summed angular distance from generated token IDs.

        If prompt_ids is None, discard the initial context-width tokens as
        observations, since their original contexts are unknown. An empty
        prompt list, by contrast, specifies a known empty initial context.
        """
        N = index(vocab_size)
        if N <= 0:
            raise ValueError("vocab_size must be positive.")
        c = self.config
        h = c.context_width
        ids = [index(t) for t in token_ids]
        prompt = [] if prompt_ids is None else [index(t) for t in prompt_ids]
        if any(t < 0 or t >= N for t in prompt + ids):
            raise ValueError("Token ID is outside the model vocabulary.")
        start = h if prompt_ids is None else 0
        if len(ids) <= start:
            raise ValueError("No observations with a known context.")

        all_ids = prompt + ids
        offset = len(prompt)
        columns = []
        permuted_indices = np.empty(len(ids) - start, dtype=np.int64)
        rotations = np.empty_like(permuted_indices)

        for j, t in enumerate(range(start, len(ids))):
            pos = offset + t
            context = all_ids[max(0, pos - h):pos]
            G_t, v_t, pi_t = self._gen_side_info(decode_context(context), N)
            columns.append(G_t)
            permuted_indices[j] = pi_t[ids[t]]
            rotations[j] = v_t
            # No need to retain vocabulary permutations across steps.
            del pi_t

        G = np.asarray(columns, dtype=object).T
        C_hat = estimate_codeword_angles(permuted_indices, rotations, N, c.r)
        # Floating-point modulo can occasionally round to the upper endpoint.
        C_hat[C_hat >= 2 * np.pi] = 0.0
        return decode_message(
            C_hat, G, c.p, c.phi,
            batch_size=c.decoder_batch_size,
            device=c.device,
        )