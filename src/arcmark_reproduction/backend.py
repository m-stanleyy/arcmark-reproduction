'''
Script to enable optional GPU support for decoding using cupy.
Allows batched GPU execution for eq 10, 11.
'''

from types import ModuleType

import numpy as np


def select_backend(
    device: str,
    gpu_compatible: bool = True,
) -> ModuleType:
    """Select NumPy or CuPy for numerical computation."""

    if device not in {"auto", "cpu", "cuda"}:
        raise ValueError(f"Invalid device: {device}")

    if device == "cpu":
        return np

    if not gpu_compatible:
        if device == "cuda":
            raise ValueError(
                "Parameters exceed the GPU arithmetic precision limit."
            )
        return np

    try:
        import cupy as cp

        if cp.is_available():
            return cp

    except (ImportError, RuntimeError):
        pass

    if device == "cuda":
        raise RuntimeError("CUDA backend is unavailable.")

    return np