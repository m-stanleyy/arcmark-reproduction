import numpy as np
import numpy.typing as npt
import ot

TWO_PI = 2*np.pi

def angular_dist(
        theta_1: npt.ArrayLike,
        theta_2: npt.ArrayLike,
        ) -> npt.NDArray[np.float64] | np.float64:
    ''' compute angular distance between theta_1 and theta_2 using broadcasting 
    assumes theta_1 and theta_2 are in [0, 2pi)
    '''
    theta_1 = np.asarray(theta_1, dtype=np.float64)
    theta_2 = np.asarray(theta_2, dtype=np.float64)
    arg1 = np.abs(theta_1 - theta_2)
    arg2 = TWO_PI - arg1
    d = np.minimum(arg1, arg2)
    return d

def construct_cost_matrix(
        C_t: int,
        pi_t_nonzero: npt.NDArray[np.int64],
        N: int,
        p: int,
        r: int,
        phi: float,
        ) -> npt.NDArray[np.float64]:
    ''' '''
    # calculate permuted token angles
    token_thetas = (TWO_PI / N) * pi_t_nonzero

    # calculate possible codeword rotations
    C_t_theta = (C_t / p) * TWO_PI
    rotation_thetas = (TWO_PI / r) * np.arange(r)
    Z_t_thetas = np.mod(
        C_t_theta + rotation_thetas + phi, TWO_PI)
    
    # introduce dimensions for broadcast
    token_thetas = token_thetas[:, np.newaxis]
    Z_t_thetas = Z_t_thetas[np.newaxis, :]

    cost_matrix = angular_dist(token_thetas, Z_t_thetas)
    return cost_matrix

def solve_OT(
        Q_nonzero: npt.NDArray[np.float64],
        P_Z_t: npt.NDArray[np.float64],
        M: npt.NDArray[np.float64],
        ) -> npt.NDArray[np.float64]:
    '''Solve entropy-regularized OT using sinkhorn (POT lib). 
    Returns joint dist.
    '''
    T = ot.sinkhorn(
        a=Q_nonzero,
        b=P_Z_t,
        M=M,
        reg=0.05,
        method="sinkhorn_log",
        numItermax=2000,
        stopThr=1e-9,
    )

    if not np.all(np.isfinite(T)):
        raise RuntimeError("Transport matrix contains nonfinite values.")

    if np.any(T < 0):
        raise RuntimeError("Transport matrix contains negative values.")

    row_error = np.sum(np.abs(T.sum(axis=1) - Q_nonzero))
    col_error = np.sum(np.abs(T.sum(axis=0) - P_Z_t))
    if row_error > 1e-8 or col_error > 1e-8:
        raise RuntimeError(    
            f"OT solver failed to satisfy marginal constraints: "
            f"row_error={row_error:.3e}, "
            f"col_error={col_error:.3e}")


    return T

def embed_message(
        Q_X_t: npt.NDArray[np.float64],
        C_t: int,
        v_t: int,
        pi_t: npt.NDArray[np.int64],
        p: int,
        r: int,
        phi: float,
        ) -> npt.NDArray[np.float64]:
    ''' '''
    if not np.all(np.isfinite(Q_X_t)):
        raise ValueError("Probabilities must be finite.")
    if np.any(Q_X_t < 0):
        raise ValueError("Probabilities must be nonnegative.")
    if not np.isclose(Q_X_t.sum(), 1.0, rtol=0, atol=1e-8):
        raise ValueError("Probabilities must sum to one.")
    N = len(pi_t)
    if Q_X_t.shape != (N,):
        raise ValueError("Probability distribution and vocabulary must match.")
    if not 0 <= v_t < r:
        raise ValueError("Rotation index must be in [0, r-1].")

    # retain only non-zero elements of Q and corresponing permutation
    nonzero_indices = np.flatnonzero(Q_X_t > 0)
    Q_nonzero = Q_X_t[nonzero_indices]
    pi_t_nonzero = pi_t[nonzero_indices]

    # construct cost matrix only for non-zero prob tokens
    cost_matrix = construct_cost_matrix(C_t, pi_t_nonzero, N, p, r, phi)

    # marginal Z_t dist
    P_Z_t = np.full(r, 1/r, dtype=np.float64)

    # Solve entropy-regularized optimal transport.
    T = solve_OT(Q_nonzero, P_Z_t, cost_matrix)
    
    # eq 7, obtain joint and extract conditional dist
    Q_joint = T[:, v_t]
    Q_conditional = Q_joint / Q_joint.sum() # use instead of r*T_vt due to approx residuals

    # Reconstruct full vocabulary distribution.
    Q_watermarked = np.zeros(N, dtype=np.float64)
    Q_watermarked[nonzero_indices] = Q_conditional

    return Q_watermarked