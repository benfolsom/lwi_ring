"""Numba kernels for the per-particle loops of the ring step.

Each kernel does, particle by particle and in the same order, the arithmetic of the NumPy expressions it replaces, so the
results agree with them to the last bit where NumPy's own loops are plain IEEE operations. NumPy's complex multiply is compiled
with fused multiply-adds on some platforms (Apple arm64: re = fma(ar, br, -ai bi), im = fma(ar, bi, ai br)); `cmul` does the same
there, so the kernels match NumPy bit for bit on the Mac. Elsewhere they agree with NumPy to rounding.
"""
from __future__ import annotations

import numpy as np
from llvmlite import ir
from numba import njit, types
from numba.extending import intrinsic

from scipy.constants import c as C          # = core.pic.kernels.C


@intrinsic
def _fma(typingctx, x, y, z):
    sig = types.float64(types.float64, types.float64, types.float64)

    def codegen(context, builder, signature, args):
        d = ir.DoubleType()
        fn = builder.module.declare_intrinsic("llvm.fma", [d], ir.FunctionType(d, [d, d, d]))
        return builder.call(fn, args)
    return sig, codegen


@njit(inline="always")
def cmul(ar, ai, br, bi):
    """(ar + i ai)(br + i bi) as NumPy's complex multiply on Apple arm64."""
    return _fma(ar, br, -(ai * bi)), _fma(ar, bi, ai * br)


@njit(cache=True)
def wfb_pickup(bb, qq, zl, nb, lmax):
    """Per slice bin and harmonic l = 1..lmax: sum of q z^l (real and imaginary parts, in particle order, as np.bincount).

    Replaces: zp = 1; for l: zp = zp * zl; v = qq * zp; bincount(bb, v.real), bincount(bb, v.imag)."""
    re = np.zeros((lmax, nb))
    im = np.zeros((lmax, nb))
    for i in range(bb.size):
        b, q = bb[i], qq[i]
        xr, xi = zl[i].real, zl[i].imag
        pr, pi = 1.0, 0.0
        for l in range(lmax):
            pr, pi = cmul(pr, pi, xr, xi)
            re[l, b] += q * pr
            im[l, b] += q * pi
    return re, im


@njit(cache=True)
def powers(zb, lmax):
    """(n, lmax) complex: column m is zb**m by repeated multiplication (pw[:, m] = pw[:, m - 1] * zb, pw[:, 0] = 1)."""
    n = zb.size
    pw = np.empty((n, lmax), np.complex128)
    for i in range(n):
        xr, xi = zb[i].real, zb[i].imag
        pr, pi = 1.0, 0.0
        pw[i, 0] = complex(pr, pi)
        for m in range(1, lmax):
            pr, pi = cmul(pr, pi, xr, xi)
            pw[i, m] = complex(pr, pi)
    return pw


@njit(cache=True)
def _velocity(u, c):
    n = u.shape[0]
    v = np.empty((n, 3))
    for i in range(n):
        g = np.sqrt(1 + ((u[i, 0] * u[i, 0] + u[i, 1] * u[i, 1]) + u[i, 2] * u[i, 2]))
        for k in range(3):
            v[i, k] = (c * u[i, k]) / g
    return v


def velocity(s) -> np.ndarray:
    """Species.velocity_m_s (C u / sqrt(1 + |u|^2)), bit for bit."""
    return _velocity(np.ascontiguousarray(s.momentum_mc, dtype=np.float64), C)


@njit(cache=True)
def grid_coordinates(position, cx, cy, cz, half, sx, sy, circ, half_circ, lab_dz, order, nx, ny):
    """RingFields.coordinates: cell coordinates (n, 3) and whether every transverse stencil stays on the grid."""
    n = position.shape[0]
    co = np.empty((n, 3))
    ok = True
    for i in range(n):
        x = (position[i, 0] - cx + half) / sx - 0.5 + 2
        y = (position[i, 1] - cy + half) / sy - 0.5 + 2
        co[i, 0], co[i, 1] = x, y
        co[i, 2] = ((position[i, 2] - cz + half_circ) % circ) / lab_dz - 0.5
        if order == 2:
            bx, by = np.floor(x + 0.5) - 1, np.floor(y + 0.5) - 1
        else:
            bx, by = np.floor(x + 0), np.floor(y + 0)
        if bx < 0 or by < 0 or bx + order >= nx or by + order >= ny:
            ok = False
    return co, ok
