from .config import ArcMarkConfig
from collections.abc import Sequence
import numpy as np
from hashlib import sha256
import unicodedata
import random
import numpy.typing as npt


def generate_key(seed: int) -> int:
    ''' use PCG64 to generate a 31 bit secret key '''
    rng = np.random.Generator(np.random.PCG64(seed=seed))
    key = int(rng.integers(low=0, high=2**31))
    return key

def generate_seeds(
        key: int,
        tokens: Sequence[str]
        ) -> tuple[int, ...]:
    '''generate domain-seperated seeds for sampling 
    SHA-256 hash of secret key and h previous tokens 
    '''
    if not 0 <= key < 2**31:
        raise ValueError("Secret key must be a 31-bit unsigned integer.")
    
    # convert key to bytes
    key_bytes = key.to_bytes(4, byteorder="big")

    # unicode norm history tokens and convert to bytes
    context = unicodedata.normalize("NFC", "".join(tokens))
    context_bytes = context.encode("utf-8")

    # common seed at time t
    S_t = sha256(key_bytes + context_bytes).digest()

    # domain seperated seeds at time t
    S_G_t = int.from_bytes(
        sha256(S_t + b"generator").digest(), "big")
    S_v_t = int.from_bytes(
        sha256(S_t + b"rotation").digest(), "big")
    S_pi_t = int.from_bytes(
        sha256(S_t + b"permutation").digest(), "big")
    
    return S_G_t, S_v_t, S_pi_t

def sample_column(
        seed: int,
        k: int,
        p: int,
        ) -> tuple[int, ...]:
    ''' sample G_t ~ U([0:p-1]^k) '''
    rng = random.Random(seed)
    return tuple(rng.randrange(0, p) for _ in range(0, k))

def sample_rotation(
        seed: int,
        r: int,
        ) -> int:
    ''' sample v_t ~ U([0:r-1]) '''
    rng = random.Random(seed)
    return rng.randrange(0, r)

def sample_permutation(
        seed: int,
        N: int,
        ) -> npt.NDArray[np.int64]:
    ''' sample a uniformly random permutation of the vocab at time t 
    The returned array maps each token i to its permuted index pi_t[i]
    '''
    rng = np.random.Generator(np.random.PCG64(seed=seed))
    return rng.permutation(N).astype(np.int64, copy=False)

def generate_side_info(
        key: int,
        tokens: Sequence[str],
        k: int,
        p: int,
        r: int,
        N: int,
        ) -> tuple[
            tuple[int, ...],
            int,
            npt.NDArray[np.int64]
            ]:
    ''' generate G_t, v_t, pi_t '''
    if N <= 0:
        raise ValueError("Vocabulary size must be positive.")

    # gen seeds
    S_G_t, S_v_t, S_pi_t = generate_seeds(key, tokens)

    # sample side info at time t
    G_t = sample_column(S_G_t, k, p)
    v_t = sample_rotation(S_v_t, r)
    pi_t = sample_permutation(S_pi_t, N)

    return G_t, v_t, pi_t