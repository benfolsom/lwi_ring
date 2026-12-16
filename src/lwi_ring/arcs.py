"""Real arcs: combined-function bends, quadrupoles and thin sextupoles in every arc of a periodic solenoid lattice.

Config.arc_lattice describes one arc, from the end of the straight, as [[kind, length_m, k1, h, k2l], ...]:
    "drift"  length only;
    "cf"     sector combined-function bend: x'' = (p0/p) (-(h^2 + k1) x + h delta), y'' = (p0/p) k1 y;
    "quad"   as "cf" with h = 0;
    "sext"   thin (length 0): dx' = -(p0/p) k2l (x^2 - y^2)/2, dy' = (p0/p) k2l x y; an optional sixth entry rolls it by an
             angle (rad) about the axis, with the sign of the cell's solenoid polarity (so it follows the Larmor rotation of
             the dispersion in alternating cells).
Config.arc_lattice_cells ([[cell index, arc], ...], default None) replaces the arc of the given cells (cell j: the arc after
straight j), e.g. for dispersion suppressors; each arc must still fill arc_length_m. The bending is not checked against 2 pi
(the lab frame stays straight, see below), and gamma_t must be updated to the new lattice.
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
from numba import njit, prange
from scipy.constants import c as _C, elementary_charge as _E, proton_mass as _MP

KINDS = ("drift", "cf", "quad", "sext")


def arcs_by_cell(cfg) -> list:
    """The arc element list of each cell: Config.arc_lattice, with the Config.arc_lattice_cells replacements."""
    arcs = [cfg.arc_lattice] * cfg.lattice_periods
    for j, arc in (getattr(cfg, "arc_lattice_cells", None) or []):
        arcs[int(j)] = arc
    return arcs


def validate_arc_cells(cells, periods: int, arc_length: float) -> None:
    if not isinstance(cells, (list, tuple)) or not cells:
        raise ValueError("arc_lattice_cells must be a non-empty list of [cell index, arc]")
    seen = set()
    for item in cells:
        if not isinstance(item, (list, tuple)) or len(item) != 2 or isinstance(item[0], bool) or not isinstance(item[0], int) \
                or not 0 <= item[0] < periods or item[0] in seen:
            raise ValueError(f"arc_lattice_cells: entries are [cell index in 0..{periods - 1}, arc], each cell once")
        seen.add(item[0])
        validate_arc_lattice(item[1], arc_length)


def validate_arc_lattice(elements, arc_length: float) -> None:
    if not isinstance(elements, (list, tuple)) or not elements:
        raise ValueError("arc_lattice must be a non-empty list of [kind, length_m, k1, h, k2l]")
    total = 0.0
    for e in elements:
        if not (len(e) == 5 or (len(e) == 6 and e[0] == "sext")) or e[0] not in KINDS \
                or not all(math.isfinite(float(v)) for v in e[1:]):
            raise ValueError(f"arc_lattice element {e!r}: [kind in {KINDS}, length_m, k1, h, k2l(, roll for sext)], all finite")
        length = float(e[1])
        if length < 0 or (e[0] == "sext") != (length == 0):
            raise ValueError(f"arc_lattice element {e!r}: sextupoles are thin (length 0), other elements have length > 0")
        if e[0] == "quad" and float(e[3]):
            raise ValueError("arc_lattice: a quad has h = 0")
        total += length
    if abs(total - arc_length) > 1e-9 * max(1.0, arc_length):
        raise ValueError(f"arc_lattice lengths sum to {total} m, the arc is {arc_length} m")


@njit(cache=True)
def _block(k: float, length: float):
    """2x2 block (c, s, c', s') of u'' = -k u over length (k of either sign)."""
    if k > 1e-14:
        r = math.sqrt(k); a = r * length
        return math.cos(a), math.sin(a) / r, -r * math.sin(a), math.cos(a)
    if k < -1e-14:
        r = math.sqrt(-k); a = r * length
        return math.cosh(a), math.sinh(a) / r, r * math.sinh(a), math.cosh(a)
    return 1.0, length, 0.0, 1.0


@njit(cache=True, parallel=True)
def _transport_kernel(sec, bg, span, x0, u0, z0, position, momentum):
    """ArcElements.transport for every particle (sec rows: lo, hi, kx2, ky2, h, k2l, roll; tiled over three turns)."""
    n, ns = len(z0), len(sec)
    for p in prange(n):
        a0, a1 = z0[p], position[p, 2]
        lo, hi = min(a0, a1), max(a0, a1)
        i0 = np.searchsorted(sec[:, 0], lo, side="right") - 1
        hit = False
        for j in range(span):
            e = min(max(i0 + j, 0), ns - 1)
            if (min(hi, sec[e, 1]) - max(lo, sec[e, 0])) > 0 and (sec[e, 2] != 0 or sec[e, 3] != 0 or sec[e, 4] != 0):
                hit = True
            if sec[e, 5] != 0 and lo < sec[e, 0] and sec[e, 0] <= hi:
                hit = True
        if not hit:
            continue
        ux, uy, uzz = u0[p, 0], u0[p, 1], u0[p, 2]
        unorm = math.sqrt(ux * ux + uy * uy + uzz * uzz)
        delta = unorm / bg - 1.0
        f = 1.0 / (1.0 + delta)
        x, xp = x0[p, 0], ux / uzz
        y, yp = x0[p, 1], uy / uzz
        for j in range(span):
            e = min(max(i0 + j, 0), ns - 1)
            ell = max(min(a1, sec[e, 1]) - max(a0, sec[e, 0]), 0.0)
            kx, ky, drive = sec[e, 2] * f, sec[e, 3] * f, sec[e, 4] * delta * f
            c, sn, cp, sp = _block(kx, ell)
            if abs(kx) <= 1e-14:
                dx = drive * ell * ell / 2
            else:
                dx = drive * (1 - c) / kx
            dxp = drive * sn
            x, xp = c * x + sn * xp + dx, cp * x + sp * xp + dxp
            c, sn, cp, sp = _block(ky, ell)
            y, yp = c * y + sn * yp, cp * y + sp * yp
            if sec[e, 5] != 0 and a0 < sec[e, 0] and sec[e, 0] <= a1:
                k2l = sec[e, 5] * f
                ca, sa = math.cos(sec[e, 6]), math.sin(sec[e, 6])
                uu, vv = ca * x + sa * y, -sa * x + ca * y          # sextupole frame (rolled)
                dU, dV = -0.5 * k2l * (uu * uu - vv * vv), k2l * uu * vv
                xp, yp = xp + ca * dU - sa * dV, yp + sa * dU + ca * dV
        uz = unorm / math.sqrt(1 + xp * xp + yp * yp)
        position[p, 0], position[p, 1] = x, y
        momentum[p, 0], momentum[p, 1], momentum[p, 2] = xp * uz, yp * uz, uz


def _layout(cfg, track):
    """Thick elements (lo, hi, kx2, ky2, h) and thin sextupoles (z, k2l, roll) over the whole ring, sorted."""
    thick, thin = [], []
    for start, sign, arc in zip(track.starts, track.sign, arcs_by_cell(cfg)):
        z = start + track.ls
        for e in arc:
            kind, length, k1, h, k2l = e[:5]
            length, k1, h, k2l = float(length), float(k1), float(h), float(k2l)
            if kind == "sext":
                thin.append((z, k2l, sign * float(e[5]) if len(e) > 5 else 0.0))
            elif kind in ("cf", "quad"):
                thick.append((z, z + length, h * h + k1, -k1, h))
            z += length
    thick.sort(key=lambda t: t[0])
    thin.sort(key=lambda t: t[0])
    return np.array(thick, float).reshape(-1, 5), np.array(thin, float).reshape(-1, 3)


class ArcElements:
    """The arc elements acting on the protons, all inside the half-drifts (transport): exact linear maps through the thick
    elements and thin sextupole kicks at each sextupole's position, in order.

    Inside a half-drift a proton whose path overlaps a thick element is carried by the exact s-map of each section it
    crosses (x'' = -(kx/(1+delta)) x + h delta/(1+delta), y'' = -(ky/(1+delta)) y, slopes x' = u_x/u_z, |u| conserved);
    edge_drift has already moved it on a straight line there, which is exact in the field-free parts. A half-step must
    not reach from a solenoid edge into a thick element (checked: the arc's first and last drifts must be longer).
    """

    def __init__(self, cfg, p: dict, track):
        self.cfg = cfg
        self.length = cfg.circumference_m
        # sections (lo, hi, kx2, ky2, h, k2l, roll): thick elements and drifts, and the thin sextupoles as zero-length rows
        sections = []
        arcs = arcs_by_cell(cfg)
        for start, sign, arc in zip(track.starts, track.sign, arcs):
            z = start + track.ls
            for e in arc:
                kind, length, k1, h, k2l = e[0], float(e[1]), float(e[2]), float(e[3]), float(e[4])
                if kind == "sext":
                    sections.append((z, z, 0.0, 0.0, 0.0, k2l, sign * float(e[5]) if len(e) > 5 else 0.0))
                elif kind == "drift":
                    sections.append((z, z + length, 0.0, 0.0, 0.0, 0.0, 0.0))
                else:
                    sections.append((z, z + length, h * h + k1, -k1, h, 0.0, 0.0))
                z += length
        sec = np.array(sections, float)
        tiles = np.concatenate([sec + np.array([sh, sh, 0, 0, 0, 0, 0]) for sh in (-self.length, 0.0, self.length)])
        self.sec = tiles[np.argsort(tiles[:, 0], kind="stable")]
        lengths = sec[:, 1] - sec[:, 0]
        self.min_sec = float(np.min(lengths[lengths > 0]))
        self.n_thin_max = max(sum(1 for e in arc if e[0] == "sext") for arc in arcs)
        self.edge_clearance = math.inf
        for arc in arcs:
            if not any(e[0] in ("cf", "quad") for e in arc):
                continue
            lead, trail = 0.0, 0.0
            for e in arc:
                if e[0] in ("cf", "quad"):
                    break
                lead += float(e[1])
            for e in reversed(arc):
                if e[0] in ("cf", "quad"):
                    break
                trail += float(e[1])
            self.edge_clearance = min(self.edge_clearance, lead, trail)
        thick, thin = _layout(cfg, track)
        shifts = (-self.length, 0.0, self.length)
        th = np.concatenate([thick + np.array([s, s, 0, 0, 0]) for s in shifts]) if len(thick) else thick
        self.thick = th[np.argsort(th[:, 0], kind="stable")] if len(th) else th
        tn = np.concatenate([thin + np.array([s, 0, 0]) for s in shifts]) if len(thin) else thin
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
        """Replace the straight half-drift by the exact arc map for protons whose path [z0, z1] overlaps a thick element or
        crosses a sextupole (kicked at its position, in order with the magnets, |u| conserved). Compiled, one particle per
        iteration (threaded with Config.cpu_threads); the operations are those of the earlier vectorised NumPy form."""
        if not len(z0):
            return
        z1 = s.position_m[:, 2]
        span = int(math.ceil(float(np.max(np.abs(z1 - z0))) / self.min_sec)) + 3 + self.n_thin_max
        _transport_kernel(self.sec, float(self.bg), int(span), np.ascontiguousarray(x0, dtype=np.float64),
                          np.ascontiguousarray(u0, dtype=np.float64), np.ascontiguousarray(z0, dtype=np.float64),
                          s.position_m, s.momentum_mc)

    def kicks(self, beams: list, meta: list, dt: float) -> list:
        """No midpoint kicks: thick elements and sextupoles act inside the half-drifts (transport)."""
        return [None] * len(beams)

    def describe(self) -> dict:
        return dict(arc_lattice=self.cfg.arc_lattice, arc_lattice_cells=getattr(self.cfg, "arc_lattice_cells", None),
                    thick_elements=int(len(self.thick) // 3),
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
        self.CO = co0.table                                          # (nodes, 4): closed orbit at delta = 0 (lattice errors)
        self.track, self.cfg = track, cfg
        self.bg0 = p["gamma"] * p["beta"]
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

    def mode_emittances(self, position: np.ndarray, momentum: np.ndarray, weight: np.ndarray, bg: float) -> list:
        """Normalised emittances of the two eigenmodes from the particles' own actions: with X = (x, x', y, y') (x' = u_x/u_z)
        less the closed orbit and the dispersion D delta at each particle's z (delta = |u|/bg - 1), the amplitude of mode k is
        a_k = V_k(z)^H J X and eps_k = 2 <|a_k|^2> bg (eps_k = eps for the matched load). Each |a_k| is an invariant of the
        linear optics, so unlike the rms of a snapshot this does not depend on where along the lattice the bunch is."""
        z = position[:, 2]
        delta = np.linalg.norm(momentum, axis=1) / bg - 1
        X = np.column_stack([position[:, 0], momentum[:, 0] / momentum[:, 2], position[:, 1], momentum[:, 1] / momentum[:, 2]])
        X = X - self._interp(z, self.CO) - self._interp(z, self.D) * delta[:, None]
        V = self._interp(z, self.V)                                   # (n, 4, 2)
        # inside a solenoid the slopes are not canonical: x'_c = x' - K y, y'_c = y' + K x with K = q B / (2 p) (signed,
        # the present field), applied to the particle and to the eigenvectors alike
        follow = self.cfg.ramp_solenoid_follow if self.cfg.ramp_final_energy_mev is not None else 0.0
        b = self.cfg.solenoid_bz_t * ((1 - follow) + follow * bg / self.bg0)
        K = b * _E / (2 * _MP * _C * bg) * self.track.field_sign(np.ascontiguousarray(z, dtype=np.float64) % self.length)
        X[:, 1] -= K * X[:, 2]; X[:, 3] += K * X[:, 0]
        V = V.copy()
        V[:, 1, :] -= K[:, None] * V[:, 2, :]; V[:, 3, :] += K[:, None] * V[:, 0, :]
        J = np.array([[0, 1, 0, 0], [-1, 0, 0, 0], [0, 0, 0, 1], [0, 0, -1, 0]], float)
        JX = X @ J.T
        a = np.einsum("nik,ni->nk", np.conj(V), JX)                   # (n, 2)
        return [float(2 * np.average(np.abs(a[:, k])**2, weights=weight) * bg) for k in range(2)]

    def twiss(self, z: np.ndarray, plane: int) -> tuple[np.ndarray, np.ndarray]:
        S = self._interp(z, self.S1)
        a = 2 * plane
        return S[:, a, a], -S[:, a, a + 1]

    def describe(self) -> dict:
        return dict(tunes_fractional=self.tunes.tolist(), eigen_emittance_m_rad=self.eps,
                    beta_like_max_m=[float(self.S1[:, 0, 0].max()), float(self.S1[:, 2, 2].max())],
                    dispersion_max_m=float(np.max(np.hypot(self.D[:, 0], self.D[:, 2]))),
                    alpha_c=self.alpha_c, gamma_t=self.gamma_t if math.isfinite(self.gamma_t) else None)
