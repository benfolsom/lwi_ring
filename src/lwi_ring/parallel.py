"""Multi-core CPU kernels (Config.cpu_threads): the per-particle loops of the field gather and the Boris push, threaded.

The arithmetic per particle is that of the serial reference kernels in core.pic.kernels (same operations in the same
order, no fastmath), so the results do not depend on the thread count. The charge deposit stays serial (a threaded
deposit would change the summation order). The FFTs of the field solve use SciPy's workers (RingFields).
"""
from __future__ import annotations

from typing import Any

import numpy as np
from numba import njit, prange

from core.pic import kernels
from core.pic.backend import NumpyBackend

C = kernels.C
stencil = kernels.stencil


@njit(cache=True, parallel=True)
def gather_threaded(coordinates: Any, field: Any, order: int) -> np.ndarray:
    result = np.zeros((len(coordinates), field.shape[3]))
    for p in prange(len(coordinates)):
        i, wx = stencil(coordinates[p, 0], order)
        j, wy = stencil(coordinates[p, 1], order)
        k, wz = stencil(coordinates[p, 2], order)
        for a in range(order + 1):
            for b in range(order + 1):
                for d in range(order + 1):
                    for c in range(field.shape[3]):
                        result[p, c] += field[i + a, j + b, k + d, c] * wx[a] * wy[b] * wz[d]
    return result


@njit(cache=True, parallel=True)
def boris_threaded(u: Any, electric: Any, magnetic: Any, charge_mass: Any, dt: float) -> Any:
    """Relativistic Boris rotation of u = p/(mc), using physical q/m (as core.pic.kernels.boris_kernel)."""
    result = np.empty_like(u)
    for p in prange(len(u)):
        half_step = charge_mass[p] * dt / 2.0
        minus = u[p] + half_step * electric[p] / C
        gamma = np.sqrt(1.0 + np.dot(minus, minus))
        t = half_step * magnetic[p] / gamma
        s = 2.0 * t / (1.0 + np.dot(t, t))
        prime = minus + np.cross(minus, t)
        result[p] = minus + np.cross(prime, s) + half_step * electric[p] / C
    return result


class ThreadedBackend(NumpyBackend):
    """The CPU backend with the threaded gather and push (deposit, current and solve unchanged)."""

    name: str = "cpu_numpy_numba_float64_threaded"
    gather = staticmethod(gather_threaded)
    push = staticmethod(boris_threaded)


def set_threads(n: int) -> None:
    """Numba's thread count for this process (at most NUMBA_NUM_THREADS, which must be set before numba is imported)."""
    import numba
    if n > numba.config.NUMBA_NUM_THREADS:
        raise ValueError(f"cpu_threads = {n} but NUMBA_NUM_THREADS = {numba.config.NUMBA_NUM_THREADS}: raise the environment variable")
    numba.set_num_threads(n)
