import numpy as np
import numpy.typing as npt

from operator import index
from .backend import select_backend
from .math_utils import TWO_PI, angular_dist


def estimate_codeword_angles(
        permuted_indices: npt.NDArray[np.int64],
        rotations: npt.NDArray[np.int64],
        N: int,
        r: int,
        ) -> npt.NDArray[np.float64]:
    ''' 
    Each index t of permuted_indices corresponds to PI_t(x_t)
    Each index t of rotations corresponds to v_t
    '''
    # estimate channel inputs
    z_hat = (TWO_PI / N) * permuted_indices
    # estimate codewords
    C_hat = np.mod(
        z_hat - ((TWO_PI / r) * rotations),
        TWO_PI
        )
    return C_hat

def gen_candidate_message_batch(
        start: int,
        stop: int,
        k: int,
        *,
        xp=np,
        ):
    ''' gen k bit candidate messages in range [start, stop) '''

    if k <= 0:
        raise ValueError("Message length must be positive.")

    if not 0 <= start <= stop <= 2**k:
        raise ValueError("Invalid candidate batch range.")

    # vectorized path
    if k <= 63:
        indices = xp.arange(
            start, stop, dtype=xp.uint64
        )

        shifts = xp.arange(
            k - 1, -1, -1, dtype=xp.int64
        ).astype(xp.uint64)

        messages = (
            (indices[:, None] >> shifts[None, :]) & 1
        )

        return messages.astype(xp.uint8)

    # Arbitrary-precision candidate indices.
    messages = [
        [(i >> shift) & 1 for shift in range(k - 1, -1, -1)]
        for i in range(start, stop)
    ]

    return xp.asarray(messages, dtype=xp.uint8)

def construct_candidate_codewords(
        M,
        G,
        p: int,
        phi: float,
        *,
        xp=np,
        ):
    ''' eq 10 '''

    if xp is np:
        C = (M @ G) % p
    
    else: # fp64 GEMM on gpu
        C = (M.astype(xp.float64) @ G).astype(xp.int64) % p

    # convert to FP
    C = xp.asarray(C / p, dtype=xp.float64)

    C_ang = xp.mod(C * TWO_PI + phi, TWO_PI)

    return C_ang

def compute_distances(
        C_ang,
        C_hat,
        *,
        xp=np,
        ):
    ''' eq 11 '''

    distances = angular_dist(C_hat, C_ang, xp=xp)

    return xp.sum(distances, axis=1, dtype=xp.float64)

def decode_message(
        C_hat: npt.NDArray[np.float64],
        G: npt.ArrayLike,
        p: int,
        phi: float,
        batch_size: int = 4096,
        device: str = "auto",
        ) -> tuple[npt.NDArray[np.uint8], float]:
    

    p = index(p)
    batch_size = index(batch_size)

    if p <= 0:
        raise ValueError("p must be positive.")

    if batch_size <= 0:
        raise ValueError("Batch size must be positive.")

    if not np.isfinite(phi):
        raise ValueError("phi must be finite.")

    # Preserve arbitrary-precision generator entries.
    G_host = np.array(G, dtype=object, copy=True)

    if G_host.ndim != 2:
        raise ValueError("G must be a two-dimensional matrix.")

    k, n = G_host.shape

    if k == 0 or n == 0:
        raise ValueError("Generator matrix must be nonempty.")

    # Ensure entries are native Python integers.
    G_host = np.frompyfunc(index, 1, 1)(G_host)

    if np.any(G_host < 0) or np.any(G_host >= p):
        raise ValueError("Generator entries must be in [0, p-1].")

    C_hat = np.asarray(C_hat, dtype=np.float64)

    if C_hat.shape != (n,):
        raise ValueError("Received codeword and G must match.")

    if not np.all(np.isfinite(C_hat)):
        raise ValueError("Received angles must be finite.")

    if np.any(C_hat < 0) or np.any(C_hat >= TWO_PI):
        raise ValueError("Received angles must be in [0, 2pi).")

    # Determine safe arithmetic representations.
    max_accumulator = k * (p - 1)

    int64_max = int(np.iinfo(np.int64).max)

    int64_safe = (
        max_accumulator <= int64_max
        and p <= int64_max
    )

    gpu_safe = max_accumulator <= 2**53

    # Select numerical backend.
    xp = select_backend(
        device,
        gpu_compatible=gpu_safe,
    )

    # Prepare G once.
    if xp is np:
        if int64_safe:
            G = G_host.astype(np.int64)
        else:
            G = G_host
    else:
        G = xp.asarray(
            G_host.astype(np.float64)
        )

    # Transfer received angles once.
    C_hat = xp.asarray(C_hat, dtype=xp.float64)

    # Initialize global minimum.
    best_score = xp.asarray(np.inf, dtype=xp.float64)
    best_message = xp.zeros(k, dtype=xp.uint8)

    # Exhaustive search over all 2^k messages.
    num_candidates = 2**k

    for start in range(0, num_candidates, batch_size):
        stop = min(start + batch_size, num_candidates)

        # Generate candidate messages.
        messages = gen_candidate_message_batch(
            start, stop, k, xp=xp
        )

        # Equation (10).
        C_ang = construct_candidate_codewords(
            messages, G, p, phi, xp=xp
        )

        # Equation (11).
        scores = compute_distances(
            C_ang, C_hat, xp=xp
        )

        # Find the minimum-distance candidate in this batch.
        batch_idx = xp.argmin(scores)

        batch_score = xp.take(scores, batch_idx)
        batch_message = xp.take(
            messages, batch_idx, axis=0
        )

        # Update global minimum without GPU synchronization.
        improved = batch_score < best_score

        best_message = xp.where(
            improved,
            batch_message,
            best_message,
        )

        best_score = xp.minimum(
            best_score, batch_score
        )

    # Transfer final result back to the CPU.
    if xp is not np:
        best_message = xp.asnumpy(best_message)

    return best_message, float(best_score.item())