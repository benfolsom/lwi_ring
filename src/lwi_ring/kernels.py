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


@njit(inline="always")
def _search_right(a, x):
    """np.searchsorted(a, x, side="right") for one key: the number of entries <= x (NaN: len(a), as NumPy)."""
    lo, hi = 0, a.size
    while lo < hi:
        mid = (lo + hi) >> 1
        if a[mid] <= x:
            lo = mid + 1
        elif x != x and a[mid] == a[mid]:          # NaN key sorts after every number
            lo = mid + 1
        else:
            hi = mid
    return lo


@njit(cache=True)
def search_right(a, keys):
    """np.searchsorted(a, keys, side="right") (a sorted, no NaN in a): a first guess from the key's place between a[0] and a[-1],
    then a walk to the exact count of entries <= key (the guess affects the speed only)."""
    m = a.size
    out = np.empty(keys.size, np.int64)
    if m == 0:
        out[:] = 0
        return out
    lo0, span = a[0], a[m - 1] - a[0]
    for i in range(keys.size):
        x = keys[i]
        if not (x >= lo0) or not (span > 0):        # below the table, NaN, or a single value: plain binary search
            out[i] = _search_right(a, x)
            continue
        if x >= a[m - 1]:
            out[i] = m
            continue
        j = int((x - lo0) / span * (m - 1))
        if j < 0:
            j = 0
        if j > m - 1:
            j = m - 1
        while j > 0 and a[j] > x:
            j -= 1
        while j < m and a[j] <= x:
            j += 1
        out[i] = j
    return out


@njit(cache=True)
def interp_columns(x, xp, fp, cols):
    """np.column_stack([np.interp(x, xp, fp[k]) for k in cols]) (xp increasing, distinct): NumPy's rules and its fused
    multiply-add slope * (x - xp[j]) + fp[j] as compiled on Apple arm64."""
    n, m, nc = x.size, xp.size, cols.size
    out = np.empty((n, nc))
    for i in range(n):
        xv = x[i]
        if xv != xv:
            for c in range(nc):
                out[i, c] = xv
            continue
        if xv > xp[m - 1]:
            j = m
        elif xv < xp[0]:
            j = -1
        else:
            j = _search_right(xp, xv) - 1
        for c in range(nc):
            f = fp[cols[c]]
            if j == -1:
                out[i, c] = f[0]
            elif j == m:
                out[i, c] = f[m - 1]
            elif j == m - 1 or xp[j] == xv:
                out[i, c] = f[j]
            else:
                slope = (f[j + 1] - f[j]) / (xp[j + 1] - xp[j])
                r = _fma(slope, xv - xp[j], f[j])
                if r != r:
                    r = _fma(slope, xv - xp[j + 1], f[j + 1])
                    if r != r and f[j] == f[j + 1]:
                        r = f[j]
                out[i, c] = r
    return out


def searchsorted_right(a: np.ndarray, keys) -> np.ndarray:
    """np.searchsorted(a, keys, side="right") for float64 a and 1-D float64 keys by the kernel (exact), otherwise by NumPy."""
    a, k = np.asarray(a), np.asarray(keys)
    if a.ndim != 1 or k.ndim != 1 or k.dtype != np.float64 or a.dtype != np.float64:
        return np.searchsorted(a, k, side="right")
    return search_right(np.ascontiguousarray(a), np.ascontiguousarray(k))


@njit(cache=True)
def wfb_slices(position, w, zref, circ, binw, nb, valid, lmax):
    """The pickup of WallFeedback.apply for one beam, fused. With live = flatnonzero(w != 0):
    zz = z[live] % circ, b = slice_of(zz, zref), xy = x + 1j y (NumPy's complex arithmetic), and for the particles in valid slices
    the bincount of w and the sums of w xy^l per slice (as wfb_pickup). Returns live, zz, b, xy, q (nb,), re, im (lmax, nb)."""
    n = w.size
    cnt = 0
    for i in range(n):
        if w[i] != 0:
            cnt += 1
    live = np.empty(cnt, np.int64)
    zz = np.empty(cnt)
    b = np.empty(cnt, np.int64)
    xy = np.empty(cnt, np.complex128)
    q = np.zeros(nb)
    acc = np.zeros((nb, 2 * lmax))                          # per slice: re, im of harmonic 1, 2, ... (contiguous per slice)
    k = 0
    for i in range(n):
        if w[i] == 0:
            continue
        z = position[i, 2] % circ
        s = int(((z - zref) % circ) / binw)
        if s < 0:
            s = 0
        elif s > nb - 1:
            s = nb - 1
        tr, ti = cmul(0.0, 1.0, position[i, 1], 0.0)          # 1j * y
        xr, xi = position[i, 0] + tr, 0.0 + ti                # x + (1j * y)
        live[k], zz[k], b[k] = i, z, s
        xy[k] = complex(xr, xi)
        k += 1
        if valid[s]:
            wq = w[i]
            q[s] += wq
            pr, pi = 1.0, 0.0
            for l in range(lmax):
                pr, pi = cmul(pr, pi, xr, xi)
                acc[s, 2 * l] += wq * pr
                acc[s, 2 * l + 1] += wq * pi
    re = np.ascontiguousarray(acc[:, 0::2].T)
    im = np.ascontiguousarray(acc[:, 1::2].T)
    return live, zz, b, xy, q, re, im


@njit(cache=True)
def cross_beta_z(e, bz, c):
    """np.cross([0, 0, bz], e) / c for e (n, 3), with NumPy's operations (cp0 = 0 e2 - bz e1, cp1 = bz e0 - 0 e2, cp2 = 0 e1 - 0 e0)."""
    n = e.shape[0]
    out = np.empty((n, 3))
    for i in range(n):
        e0, e1, e2 = e[i, 0], e[i, 1], e[i, 2]
        out[i, 0] = (0.0 * e2 - bz * e1) / c
        out[i, 1] = (bz * e0 - 0.0 * e2) / c
        out[i, 2] = (0.0 * e1 - 0.0 * e0) / c
    return out


@njit(cache=True)
def outside_box(position, cx, cy, half):
    """np.any(abs(position[:, :2] - (cx, cy)) > half, axis=1)."""
    n = position.shape[0]
    out = np.empty(n, np.bool_)
    for i in range(n):
        out[i] = abs(position[i, 0] - cx) > half or abs(position[i, 1] - cy) > half
    return out


@njit(cache=True)
def element_crossings(z0, dz, moving, lost, s_m, circ):
    """Collimation: frac = ((s_m - z0) % circ) / where(moving, dz, 1); the indices with moving & ~lost & 0 < frac <= 1, and frac there."""
    n = z0.size
    idx = np.empty(n, np.int64)
    fr = np.empty(n)
    k = 0
    for i in range(n):
        if not moving[i] or lost[i]:
            continue
        f = ((s_m - z0[i]) % circ) / dz[i]
        if f > 0 and f <= 1:
            idx[k] = i
            fr[k] = f
            k += 1
    return idx[:k].copy(), fr[:k].copy()


@njit(cache=True)
def gamma_of(u):
    """np.sqrt(1 + np.sum(u**2, axis=1)) for u (n, 3)."""
    n = u.shape[0]
    g = np.empty(n)
    for i in range(n):
        g[i] = np.sqrt(1 + ((u[i, 0] * u[i, 0] + u[i, 1] * u[i, 1]) + u[i, 2] * u[i, 2]))
    return g


@njit(cache=True)
def cross3(a, b):
    """np.cross(a, b) for (n, 3) arrays, with NumPy's operations (cp0 = a1 b2 - a2 b1, ...)."""
    n = a.shape[0]
    out = np.empty((n, 3))
    for i in range(n):
        out[i, 0] = a[i, 1] * b[i, 2] - a[i, 2] * b[i, 1]
        out[i, 1] = a[i, 2] * b[i, 0] - a[i, 0] * b[i, 2]
        out[i, 2] = a[i, 0] * b[i, 1] - a[i, 1] * b[i, 0]
    return out


def gamma(s) -> np.ndarray:
    """np.sqrt(1 + np.sum(s.momentum_mc**2, axis=1)), bit for bit."""
    return gamma_of(np.ascontiguousarray(s.momentum_mc, dtype=np.float64))


@njit(cache=True)
def weighted_sums_xy(position, w):
    """np.multiply(position[:, :2], w[:, None]).sum(axis=0): NumPy sums these columns sequentially, from the first row."""
    s0, s1 = position[0, 0] * w[0], position[0, 1] * w[0]
    for i in range(1, w.size):
        s0 += position[i, 0] * w[i]
        s1 += position[i, 1] * w[i]
    return s0, s1


def average_xy(position: np.ndarray, w: np.ndarray) -> np.ndarray:
    """np.average(position[:, :2], axis=0, weights=w), bit for bit (the weight sum is NumPy's own)."""
    if len(w) == 0:
        return np.average(position[:, :2], axis=0, weights=w)
    scl = w.sum()
    if np.any(scl == 0.0):
        raise ZeroDivisionError("Weights sum to zero, can't be normalized")
    s0, s1 = weighted_sums_xy(np.ascontiguousarray(position, dtype=np.float64), np.ascontiguousarray(w, dtype=np.float64))
    return np.array([s0, s1]) / scl


@njit(cache=True)
def field_sign_k(z, circ, cell, periods, starts, hi, sign):
    """Racetrack.field_sign: sign[j] where z % circ lies in [starts[j], hi[j]) for j = floor(zz / cell) - 1 .. + 1, else 0."""
    n = z.size
    out = np.zeros(n)
    for i in range(n):
        zz = z[i] % circ
        k0 = np.int64(np.floor(zz / cell))
        for dk in (-1, 0, 1):
            j = k0 + dk
            ok = j >= 0 and j < periods
            if not ok:
                j = 0
            if ok and zz >= starts[j] and zz < hi[j]:
                out[i] = sign[j]
    return out


@njit(cache=True)
def error_kicks(z, pos, u, vz, dt, spacing, count, length, location, dk, theta, g2):
    """LatticeErrors.kicks for one beam: (angle u_z, angle (z - where)) with NumPy's operation order (see the method)."""
    n = z.size
    du = np.empty((n, 2))
    dx = np.empty((n, 2))
    for i in range(n):
        lo = z[i] - vz[i] * dt / 2
        hi = z[i] + vz[i] * dt / 2
        j = np.int64(np.floor(hi / spacing - 0.5))
        k = j % count
        where = location[k] + (j // count) * length
        a0, a1 = 0.0, 0.0
        if where > lo:
            d = where - z[i]
            gain = dk[k] * g2 * spacing
            x0 = pos[i, 0] + (u[i, 0] / u[i, 2]) * d
            x1 = pos[i, 1] + (u[i, 1] / u[i, 2]) * d
            a0 = theta[k, 0] + (gain * x0) * -1.0
            a1 = theta[k, 1] + (gain * x1) * 1.0
        du[i, 0], du[i, 1] = a0 * u[i, 2], a1 * u[i, 2]
        e = z[i] - where
        dx[i, 0], dx[i, 1] = a0 * e, a1 * e
    return du, dx
