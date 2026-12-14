"""Real arcs: combined-function bends, quadrupoles and thin sextupoles in every arc of a periodic solenoid lattice.

Config.arc_lattice describes one arc, from the end of the straight, as [[kind, length_m, k1, h, k2l], ...]:
    "drift"  length only;
    "cf"     sector combined-function bend: x'' = (p0/p) (-(h^2 + k1) x + h delta), y'' = (p0/p) k1 y;
    "quad"   as "cf" with h = 0;
    "sext"   thin (length 0): dx' = -(p0/p) k2l (x^2 - y^2)/2, dy' = (p0/p) k2l x y.
Strengths are for the reference rigidity and follow it during a ramp (with the solenoid field following too, the optics
are the same at every energy). The lab frame stays straight (z along the orbit): the bend enters only through its
focusing h^2 and the dispersion drive h delta, so the momentum compaction is not produced by the tracking; the
longitudinal model's gamma_t must be set to the lattice value (ArcOptics.gamma_t). In terms of momentum the forces are
dp_x/dt = v_z p0 (...), i.e. a kick per step of Delta u = (beta gamma)_0 * sum over elements of (path inside) * (...),
independent of the particle's own momentum: the p0/p of the equations of motion, hence the natural chromaticity, follows.
"""
from __future__ import annotations

import math

import numpy as np

KINDS = ("drift", "cf", "quad", "sext")


def validate_arc_lattice(elements, arc_length: float) -> None:
    if not isinstance(elements, (list, tuple)) or not elements:
        raise ValueError("arc_lattice must be a non-empty list of [kind, length_m, k1, h, k2l]")
    total = 0.0
    for e in elements:
        if len(e) != 5 or e[0] not in KINDS or not all(math.isfinite(float(v)) for v in e[1:]):
            raise ValueError(f"arc_lattice element {e!r}: [kind in {KINDS}, length_m, k1, h, k2l], all finite")
        length = float(e[1])
        if length < 0 or (e[0] == "sext") != (length == 0):
            raise ValueError(f"arc_lattice element {e!r}: sextupoles are thin (length 0), other elements have length > 0")
        if e[0] == "quad" and float(e[3]):
            raise ValueError("arc_lattice: a quad has h = 0")
        total += length
    if abs(total - arc_length) > 1e-9 * max(1.0, arc_length):
        raise ValueError(f"arc_lattice lengths sum to {total} m, the arc is {arc_length} m")


def _blocks(k: np.ndarray, length: np.ndarray):
    """Per-particle 2x2 blocks (c, s, c', s') of u'' = -k u over length (vectorised; k of either sign)."""
    c, sn, cp, sp = np.ones_like(k), length.copy(), np.zeros_like(k), np.ones_like(k)
    pos, neg = k > 1e-14, k < -1e-14
    if pos.any():
        r = np.sqrt(k[pos]); a = r * length[pos]
        c[pos], sn[pos], cp[pos], sp[pos] = np.cos(a), np.sin(a) / r, -r * np.sin(a), np.cos(a)
    if neg.any():
        r = np.sqrt(-k[neg]); a = r * length[neg]
        c[neg], sn[neg], cp[neg], sp[neg] = np.cosh(a), np.sinh(a) / r, r * np.sinh(a), np.cosh(a)
    return c, sn, cp, sp


def _layout(cfg, track):
    """Thick elements (lo, hi, kx2, ky2, h) and thin sextupoles (z, k2l) over the whole ring, sorted."""
    thick, thin = [], []
    for start in track.starts:
        z = start + track.ls
        for kind, length, k1, h, k2l in cfg.arc_lattice:
            length, k1, h, k2l = float(length), float(k1), float(h), float(k2l)
            if kind == "sext":
                thin.append((z, k2l))
            elif kind in ("cf", "quad"):
                thick.append((z, z + length, h * h + k1, -k1, h))
            z += length
    thick.sort(key=lambda t: t[0])
    thin.sort(key=lambda t: t[0])
    return np.array(thick, float).reshape(-1, 5), np.array(thin, float).reshape(-1, 2)


class ArcElements:
    """The arc elements acting on the protons: exact linear transport through the thick elements inside the half-drifts
    (transport), thin sextupole kicks at the step midpoint (kicks; the driver adds them like the column-end kicks).

    Inside a half-drift a proton whose path overlaps a thick element is carried by the exact s-map of each section it
    crosses (x'' = -(kx/(1+delta)) x + h delta/(1+delta), y'' = -(ky/(1+delta)) y, slopes x' = u_x/u_z, |u| conserved);
    edge_drift has already moved it on a straight line there, which is exact in the field-free parts. A half-step must
    not reach from a solenoid edge into a thick element (checked: the arc's first and last drifts must be longer).
    """

    def __init__(self, cfg, p: dict, track):
        self.cfg = cfg
        self.length = cfg.circumference_m
        sections = []
        for start in track.starts:
            z = start + track.ls
            for kind, length, k1, h, k2l in cfg.arc_lattice:
                length, k1, h = float(length), float(k1), float(h)
                if length > 0:
                    sections.append((z, z + length, h * h + k1 if kind != "drift" else 0.0, -k1 if kind != "drift" else 0.0,
                                     h if kind != "drift" else 0.0))
                z += length
        sec = np.array(sections, float)
        tiles = np.concatenate([sec + np.array([sh, sh, 0, 0, 0]) for sh in (-self.length, 0.0, self.length)])
        self.sec = tiles[np.argsort(tiles[:, 0], kind="stable")]
        self.min_sec = float(np.min(sec[:, 1] - sec[:, 0]))
        thick_lengths = [float(e[1]) for e in cfg.arc_lattice if e[0] in ("cf", "quad")]
        lead, trail = 0.0, 0.0
        for e in cfg.arc_lattice:
            if e[0] in ("cf", "quad"):
                break
            lead += float(e[1])
        for e in reversed(cfg.arc_lattice):
            if e[0] in ("cf", "quad"):
                break
            trail += float(e[1])
        self.edge_clearance = min(lead, trail) if thick_lengths else math.inf
        thick, thin = _layout(cfg, track)
        shifts = (-self.length, 0.0, self.length)
        th = np.concatenate([thick + np.array([s, s, 0, 0, 0]) for s in shifts]) if len(thick) else thick
        self.thick = th[np.argsort(th[:, 0], kind="stable")] if len(th) else th
        tn = np.concatenate([thin + np.array([s, 0]) for s in shifts]) if len(thin) else thin
        self.thin = tn[np.argsort(tn[:, 0], kind="stable")] if len(tn) else tn
        self.min_len = float(np.min(thick[:, 1] - thick[:, 0])) if len(thick) else math.inf
        self.bg = p["gamma"] * p["beta"]

    def set_reference(self, gamma: float, beta: float) -> None:
        self.bg = gamma * beta

    def check_step(self, half_path: float) -> None:
        if half_path >= self.edge_clearance:
            raise ValueError(f"arc_lattice: a half-step ({half_path:.3f} m) reaches from a solenoid edge into a magnet "
                             f"({self.edge_clearance:.3f} m of drift): more steps_per_turn")

    def transport(self, s, x0: np.ndarray, u0: np.ndarray, z0: np.ndarray) -> None:
        """Replace the straight half-drift by the exact arc map for protons whose path [z0, z1] overlaps a thick element."""
        z1 = s.position_m[:, 2]
        lo, hi = np.minimum(z0, z1), np.maximum(z0, z1)
        i0 = np.searchsorted(self.sec[:, 0], lo, side="right") - 1
        span = int(math.ceil(float(np.max(hi - lo)) / self.min_sec)) + 2 if len(z0) else 0
        thick = np.zeros(len(z0), bool)
        for j in range(span):
            e = np.clip(i0 + j, 0, len(self.sec) - 1)
            el = self.sec[e]
            ov = (np.minimum(hi, el[:, 1]) - np.maximum(lo, el[:, 0])) > 0
            thick |= ov & ((el[:, 2] != 0) | (el[:, 3] != 0) | (el[:, 4] != 0))
        idx = np.flatnonzero(thick)
        if not len(idx):
            return
        u = u0[idx]
        unorm = np.sqrt(np.sum(u * u, axis=1))
        delta = unorm / self.bg - 1.0
        f = 1.0 / (1.0 + delta)
        x, xp = x0[idx, 0].copy(), u[:, 0] / u[:, 2]
        y, yp = x0[idx, 1].copy(), u[:, 1] / u[:, 2]
        a0, a1 = z0[idx], z1[idx]
        for j in range(span):
            e = np.clip(i0[idx] + j, 0, len(self.sec) - 1)
            el = self.sec[e]
            ell = np.clip(np.minimum(a1, el[:, 1]) - np.maximum(a0, el[:, 0]), 0.0, None)
            kx, ky, drive = el[:, 2] * f, el[:, 3] * f, el[:, 4] * delta * f
            c, sn, cp, sp = _blocks(kx, ell)
            small = np.abs(kx) <= 1e-14
            dx = np.where(small, drive * ell * ell / 2, drive * (1 - c) / np.where(small, 1.0, kx))
            dxp = drive * sn
            x, xp = c * x + sn * xp + dx, cp * x + sp * xp + dxp
            c, sn, cp, sp = _blocks(ky, ell)
            y, yp = c * y + sn * yp, cp * y + sp * yp
        uz = unorm / np.sqrt(1 + xp * xp + yp * yp)
        s.position_m[idx, 0], s.position_m[idx, 1] = x, y
        s.momentum_mc[idx, 0], s.momentum_mc[idx, 1], s.momentum_mc[idx, 2] = xp * uz, yp * uz, uz

    def kicks(self, beams: list, meta: list, dt: float) -> list:
        from .driver import velocity
        out = []
        for s, info in zip(beams, meta):
            if info["role"] != "proton" or not len(s.position_m):
                out.append(None)
                continue
            z = s.position_m[:, 2]
            vz = velocity(s)[:, 2]
            lo, hi = z - vz * dt / 2, z + vz * dt / 2
            x, y = s.position_m[:, 0], s.position_m[:, 1]
            u = s.momentum_mc
            delta = np.sqrt(np.sum(u * u, axis=1)) / self.bg - 1.0
            du = np.zeros((len(z), 2))
            if False and len(self.thick):          # thick elements: exact transport in the half-drifts (transport)
                span = float(np.max(hi - lo))
                back = int(math.ceil(span / self.min_len)) + 1
                r = np.searchsorted(self.thick[:, 0], hi, side="right") - 1
                ax = np.zeros(len(z)); ay = np.zeros(len(z)); ah = np.zeros(len(z))
                for b in range(back + 1):
                    e = r - b
                    ok = e >= 0
                    e = np.where(ok, e, 0)
                    el = self.thick[e]
                    ell = np.where(ok, np.clip(np.minimum(hi, el[:, 1]) - np.maximum(lo, el[:, 0]), 0.0, None), 0.0)
                    ax += ell * el[:, 2]; ay += ell * el[:, 3]; ah += ell * el[:, 4]
                du[:, 0] = self.bg * (-ax * x + ah * delta)
                du[:, 1] = self.bg * (-ay * y)
            if len(self.thin):
                i0 = np.searchsorted(self.thin[:, 0], lo, side="right")
                i1 = np.searchsorted(self.thin[:, 0], hi, side="right")
                k2l = np.zeros(len(z))
                for j in range(int(np.max(i1 - i0)) if len(z) else 0):
                    idx = i0 + j
                    hit = idx < i1
                    k2l += np.where(hit, self.thin[np.minimum(idx, len(self.thin) - 1), 1], 0.0)
                du[:, 0] += -self.bg * 0.5 * k2l * (x * x - y * y)
                du[:, 1] += self.bg * k2l * x * y
            out.append((du, np.zeros_like(du)))
        return out

    def describe(self) -> dict:
        return dict(arc_lattice=self.cfg.arc_lattice, thick_elements=int(len(self.thick) // 3),
                    sextupoles=int(len(self.thin) // 3))


class ArcOptics:
    """Zero-current 4-D matched optics of the ring with real arcs: eigenvectors, beam matrix and dispersion along z.

    The beam is matched with equal eigen-emittances eps chosen so that the ring average of (Sigma_xx + Sigma_yy)/2 is
    sigma_m^2 (the smooth model's convention). twiss(z, plane) and emittance give the per-plane envelope that the
    column-size options use.
    """

    def __init__(self, cfg, p: dict, track, nodes: int = 4096):
        from .lattice_linear import LinearLattice
        self.length = cfg.circumference_m
        self.z = np.arange(nodes) * self.length / nodes
        lat = LinearLattice(cfg, p, track, None)
        m, cum = lat.propagate(self.z)
        m4 = m[:4, :4]
        w, v = np.linalg.eig(m4)
        if np.max(np.abs(np.abs(w) - 1)) > 1e-6:
            raise ValueError("arc_lattice: the zero-current lattice is unstable")
        J = np.array([[0, 1, 0, 0], [-1, 0, 0, 0], [0, 0, 0, 1], [0, 0, -1, 0]], float)
        vecs = []
        for i in range(4):
            if np.angle(w[i]) <= 0:
                continue
            vi = v[:, i]
            n = np.imag(np.conj(vi) @ J @ vi)
            vecs.append(vi / math.sqrt(abs(n)))
        if len(vecs) != 2:
            raise ValueError("arc_lattice: eigenvalues on the real axis (integer or half-integer tune)")
        self.tunes = np.sort(np.angle(w[np.angle(w) > 0]) / (2 * math.pi))
        V0 = np.column_stack(vecs)                                   # (4, 2) at z = 0
        self.V = np.array([c[:4, :4] @ V0 for c in cum])             # (nodes, 4, 2)
        S = np.einsum("nik,njk->nij", self.V, np.conj(self.V)).real  # per unit eigen-emittance
        self.S1 = S
        self.eps = cfg.sigma_m**2 / float(np.mean(0.5 * (S[:, 0, 0] + S[:, 2, 2])))
        self.emittance = np.array([self.eps, self.eps])
        d = 1e-6
        co0 = LinearLattice(cfg, p, track, None).closed_orbit(nodes)
        co1 = LinearLattice(cfg, p, track, None, delta=d).closed_orbit(nodes)
        self.D = (co1.table - co0.table) / d                         # (nodes, 4): D_x, D_x', D_y, D_y'
        # momentum compaction of the straight-frame model: alpha_c = (1/C) sum over bends of h D_x ds
        h = np.zeros(nodes)
        for kind_z0, kind_z1, _, _, _, hh in [s for s in lat.sections if len(s) > 5 and s[5]]:
            h[(self.z >= kind_z0) & (self.z < kind_z1)] = hh
        self.alpha_c = float(np.mean(h * self.D[:, 0]))
        self.gamma_t = 1 / math.sqrt(self.alpha_c) if self.alpha_c > 0 else math.inf

    def _interp(self, z: np.ndarray, table: np.ndarray) -> np.ndarray:
        zz = np.asarray(z) % self.length
        f = zz / self.length * len(self.z)
        i = np.floor(f).astype(np.int64) % len(self.z)
        t = (f - np.floor(f)).reshape((-1,) + (1,) * (table.ndim - 1))
        return table[i] * (1 - t) + table[(i + 1) % len(self.z)] * t

    def load(self, z: np.ndarray, g: np.ndarray, delta: np.ndarray | None) -> np.ndarray:
        """(n, 4) matched (x, x', y, y') for unit normals g (n, 4) at positions z, plus D delta."""
        V = self._interp(z, self.V)                                   # (n, 4, 2) complex
        X = math.sqrt(self.eps) * (V[:, :, 0].real * g[:, [0]] + V[:, :, 0].imag * g[:, [1]]
                                   + V[:, :, 1].real * g[:, [2]] + V[:, :, 1].imag * g[:, [3]])
        if delta is not None:
            X = X + self._interp(z, self.D) * np.asarray(delta)[:, None]
        return X

    def twiss(self, z: np.ndarray, plane: int) -> tuple[np.ndarray, np.ndarray]:
        S = self._interp(z, self.S1)
        a = 2 * plane
        return S[:, a, a], -S[:, a, a + 1]

    def describe(self) -> dict:
        return dict(tunes_fractional=self.tunes.tolist(), eigen_emittance_m_rad=self.eps,
                    beta_like_max_m=[float(self.S1[:, 0, 0].max()), float(self.S1[:, 2, 2].max())],
                    dispersion_max_m=float(np.max(np.hypot(self.D[:, 0], self.D[:, 2]))),
                    alpha_c=self.alpha_c, gamma_t=self.gamma_t if math.isfinite(self.gamma_t) else None)
