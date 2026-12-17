from collections.abc import Sequence
import numpy as np
import numpy.typing as npt

from .math_utils import TWO_PI

def encode_message(
        m: npt.NDArray[np.uint8],
        G_t: Sequence[int],
        v: int,
        p: int,
        r: int,
        phi: float,
    ) -> tuple[int, float]:
    ''' Encode message m at time t.
    
    Returns:
        C_t: codeword at time t.
        z_t: channel input at time t.  
    '''
    if m.ndim != 1:
        raise ValueError("Message must be a 1-D numpy array.")
    if len(m) != len(G_t):
        raise ValueError("Message and generator lengths must match.")
    
    
    # eq 2, codeword at time t for message m
    # use exact arbitrary-precision arithmetic to avoid overflow for large m/p
    C_t = sum(int(m_i) * int(g_i) for m_i, g_i in zip(m, G_t)) % p

    # eq 3, convert to angle and add random rotation
    C_angle = (C_t / p) * TWO_PI
    v_angle = (v / r) * TWO_PI
    z_t = np.mod(C_angle + v_angle + phi, TWO_PI)

    return C_t, float(z_t)