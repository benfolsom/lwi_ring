"""Longitudinal map of the stored electrons in the proton-free return line, with the induction correction (Config.recirc_*).

Inert unless Config.recirc_long is set (it needs recycle_stored). The ring code locks every stored electron to its own proton slice
(one macro-electron per proton). This module gives each slice two extra numbers: the longitudinal displacement s (m, positive ahead of
its proton) and the energy error d (gamma - gamma_proton) that the electron has accumulated away from the protons. Once per turn the
return-line map is applied to the electron set that has just crossed the columns:

* timing: a rigid path error (static, per-set offset, random per pass) shifts every slice by the same s;
* K sub-steps of the proton-free path recirc_path_m: the electron line density lambda(u) (electrons per metre, charge weights
  q = proton population x recirc_ratio x loss factor, at the displaced positions u + s) gives the free-space force
  dgamma/ds_path = -r_e g lambda'(u)/gamma^2 (u ahead; the head is pushed forward), then the slip ds = d/(gamma^3 beta^2) dpath;
* induction correction, feed-forward: the waveform -(1 - rho)(1 + eps) a_0(u) is derived from the line density measured at the start
  of the pass (rho the systematic gain error, eps a random per-pass error); it acts on each slice at its present position u + s
  (the waveform is a function of arrival time), is scaled down if its peak voltage exceeds recirc_vmax_v;
* feedback: after the pass the displacement of each slice from its proton (the quantile displacement measured by a pickup, plus
  correlated noise recirc_noise_m, delayed by recirc_delay passes) gets the restoring kick d -> d - kappa m with
  kappa = 2 (1 - cos 2 pi Qs) / A, A = path/(gamma^3 beta^2), i.e. a synchrotron-like tune Qs per pass (0 = no feedback), limited to
  recirc_vmax_v.

The ring sees the result as a charge factor c_j = (smoothed density of the displaced electrons at proton slice j) / (the same density
without displacement) multiplying the weight of slice j's electrons in the columns. With every slice on its proton c = 1 exactly, so an
ideal correction reproduces the stored-stream stand-in bit for bit. The state of a slice is reset when its electrons are born fresh.
Proton motion (recirc_follow_protons, default True = the original model): with True a slice's displacement s is kept relative to
its own proton, so the electron is dragged along whenever that proton slips along the bunch (coasting protons with momentum spread
move ~eta delta C per turn); that is unphysical, since the electrons do not follow individual protons, and it lets the per-slice state
built up at one place in the bunch be carried to another. With False the electron keeps its own position in the bunch frame between
passes (s -= the proton's movement since the set's previous pass), and the charge factor compares the local electron and proton line
densities, as before. Feedback reference (recirc_fb_ref): "own" measures each slice's displacement from its own proton; "line"
measures what a pickup can, the quantile displacement of the electron line against the proton line, x - F_p^-1(F_e(x)).
recirc_damp: fraction of each slice's energy error removed per pass by the feedback (a resistive term; 0 = purely restoring, which
lets noise accumulate). recirc_periodic: the return line is a closed loop as long as the ring, so the line density, its field, the
charge factors and the pickup are computed on a periodic grid of the circumference (both bunches of the ring share it); the pickup's
quantile displacement is measured from the point of lowest proton density. Without it the grid is open and cut at +-circumference/2,
which puts an artificial edge in the line density wherever charge reaches the cut (the bunches' tails once they lengthen without RF).
The defaults reproduce the original model bit for bit.
Not modelled: the longitudinal space charge of the within-turn transports, the potential step at column entry and exit, the
energy change of the ramp between passes, and the other bunch's tail.
"""
from __future__ import annotations

import numpy as np
from scipy.constants import c as C, elementary_charge as E, electron_mass as ME

R_E = 2.8179403262e-15                                      # classical electron radius, m
MEC2_EV = ME * C**2 / E


def _smooth(h: np.ndarray, sigma_bins: float, periodic: bool = False) -> np.ndarray:
    n = int(np.ceil(4 * sigma_bins))
    k = np.exp(-0.5 * (np.arange(-n, n + 1) / sigma_bins) ** 2)
    if periodic:
        return np.convolve(np.r_[h[-n:], h, h[:n]], k / k.sum(), mode="valid")
    return np.convolve(h, k / k.sum(), mode="same")


class ReturnLine:
    def __init__(self, cfg):
        self.cfg = cfg
        self.sets = int(cfg.recirc_sets)
        self.K = int(cfg.recirc_substeps)
        self.h = float(cfg.recirc_grid_m)
        self.rng = np.random.default_rng(cfg.seed * 1000003 + 86028121 + cfg.recirc_seed)
        self.s, self.d, self.c, self.hist, self.last = {}, {}, {}, {}, {}
        self.uprev = {}
        self.passes = 0
        self.follow = bool(getattr(cfg, "recirc_follow_protons", True))
        self.fb_ref = str(getattr(cfg, "recirc_fb_ref", "own"))
        self.damp = float(getattr(cfg, "recirc_damp", 0.0))
        self.circ = float(getattr(cfg, "circumference_m", 0.0) or 0.0)
        self.periodic = bool(getattr(cfg, "recirc_periodic", False)) and self.circ > 0
        if self.periodic:
            self.nper = max(1, int(round(self.circ / self.h)))
            self.h = self.circ / self.nper                   # a whole number of cells around the loop

    def create(self, name: str, n: int) -> None:
        self.s[name] = np.zeros((self.sets, n))
        self.d[name] = np.zeros((self.sets, n))
        self.c[name] = np.ones((self.sets, n))
        self.hist[name] = [[] for _ in range(self.sets)]
        self.last[name] = {}
        self.uprev[name] = np.full((self.sets, n), np.nan)

    def reset(self, name: str, set_i: int, idx) -> None:
        """Fresh electrons (new proton slice, replacement) of the set meeting the protons: on their proton, no energy error, factor 1."""
        self.s[name][set_i, idx] = 0.0
        self.d[name][set_i, idx] = 0.0
        self.c[name][set_i, idx] = 1.0
        self.uprev[name][set_i, idx] = np.nan             # born beside its proton now: no proton movement to undo

    # ---- profile -------------------------------------------------------------------------------------
    def _grid(self, u: np.ndarray, q: np.ndarray, lo: float, n: int) -> np.ndarray:
        """Charge per bin (cloud in cell) of positions u with weights q on the grid lo + h i."""
        x = (u - lo) / self.h
        i = np.floor(x).astype(int)
        f = x - i
        if self.periodic:
            i %= n
            return (np.bincount(i, weights=q * (1 - f), minlength=n)[:n]
                    + np.bincount((i + 1) % n, weights=q * f, minlength=n)[:n])
        h0 = np.bincount(i, weights=q * (1 - f), minlength=n + 2)[:n + 2]
        h1 = np.bincount(i + 1, weights=q * f, minlength=n + 2)[:n + 2]
        return h0 + h1

    def _density(self, u, q, lo, n):
        return _smooth(self._grid(u, q, lo, n), self.cfg.recirc_kernel_m / self.h, self.periodic)

    def _accel(self, u, q, lo, n, gamma):
        """Free-space dgamma per metre of path at the grid points and the grid (lambda per metre)."""
        lam = self._density(u, q, lo, n) / self.h
        grad = (np.roll(lam, -1) - np.roll(lam, 1)) / (2 * self.h) if self.periodic else np.gradient(lam, self.h)
        return -R_E * self.cfg.recirc_g * grad / gamma**2, lam

    # ---- one pass ------------------------------------------------------------------------------------
    def run_pass(self, name: str, set_i: int, u: np.ndarray, pop: np.ndarray, fb: np.ndarray, gamma: float, beta: float) -> None:
        cfg = self.cfg
        s, d = self.s[name][set_i], self.d[name][set_i]
        act = pop > 0
        s[~act] = 0.0
        d[~act] = 0.0
        if not self.follow:                              # electrons keep their own bunch-frame position between passes
            up = self.uprev[name][set_i]
            du = u - up
            if self.circ > 0:
                du = (du + 0.5 * self.circ) % self.circ - 0.5 * self.circ
            du = np.where(np.isfinite(du) & act, du, 0.0)
            s -= du
            up[:] = np.where(act, u, np.nan)
        if not act.any():                                # the bunch is gone
            self.c[name][set_i] = 1.0
            return
        q = np.where(act, pop * fb * cfg.recirc_ratio, 0.0)
        L = cfg.recirc_path_m
        slip = 1.0 / (gamma**3 * beta**2)
        A = L * slip
        # timing error of the pass
        tau = cfg.recirc_timing_m + (cfg.recirc_set_offset_m if set_i == 1 else 0.0)
        if cfg.recirc_timing_rms_m:
            tau += self.rng.normal(0, cfg.recirc_timing_rms_m)
        s[act] += tau
        ua = u[act]
        if self.periodic:                                # the closed loop: one period of the circumference
            Cc = self.circ
            lo, n = -0.5 * Cc, self.nper
            gx = lo + self.h * np.arange(n)
            ua = (ua - lo) % Cc + lo

            def ip(x, f):
                return np.interp((x - lo) % Cc + lo, gx, f, period=Cc)
        else:
            # fixed grid wide enough for every displacement reached in the pass
            pad = 6 * cfg.recirc_kernel_m + 0.5 * self.h
            lo = float(ua.min() - pad - 4 * abs(s[act]).max() - abs(tau) - 50.0)
            hi = float(ua.max() + pad + 4 * abs(s[act]).max() + abs(tau) + 50.0)
            n = int(np.ceil((hi - lo) / self.h))
            gx = lo + self.h * np.arange(n + 2)

            def ip(x, f):
                return np.interp(x, gx, f)
        a0, lam0 = self._accel(ua, q[act], lo, n, gamma)
        rho = cfg.recirc_gain_error
        eps = self.rng.normal(0, cfg.recirc_gain_random) if cfg.recirc_gain_random else 0.0
        gff = (1.0 - rho) * (1.0 + eps)
        v_ff_peak = float(np.abs(ip(ua + s[act], a0)).max() * L * MEC2_EV)
        if cfg.recirc_vmax_v and abs(gff) * v_ff_peak > cfg.recirc_vmax_v:
            gff *= cfg.recirc_vmax_v / (abs(gff) * v_ff_peak)
        ds_path = L / self.K
        sa, da = s[act], d[act]
        for _ in range(self.K):
            pos = ua + sa
            a_now, _ = self._accel(pos, q[act], lo, n, gamma)
            da += (ip(pos, a_now) - gff * ip(pos, a0)) * ds_path
            sa += slip * da * ds_path
        # feedback on the measured displacement (delayed, noisy)
        v_fb = 0.0
        if cfg.recirc_qs > 0:
            hist = self.hist[name][set_i]
            full = np.zeros(len(u))
            full[act] = sa
            if self.fb_ref == "line":                    # pickup: quantile displacement of the electron line against the proton line
                full[act] = (self._quantile_shift_periodic(ua, sa, q[act], lo, n, gx) if self.periodic
                             else self._quantile_shift(ua, sa, q[act], lo, n, gx))
            hist.append(full)                            # full length: a proton lost since then has no measurement (zero)
            m = hist[-1 - cfg.recirc_delay][act] if len(hist) > cfg.recirc_delay else np.zeros_like(sa)
            del hist[:-(cfg.recirc_delay + 1)]
            if cfg.recirc_noise_m:
                nz = self.rng.normal(0, cfg.recirc_noise_m, len(gx))
                m += ip(ua + sa, _smooth(nz, cfg.recirc_kernel_m / self.h, self.periodic) * np.sqrt(2 * np.sqrt(np.pi) * cfg.recirc_kernel_m / self.h))
            kappa = 2 * (1 - np.cos(2 * np.pi * cfg.recirc_qs)) / A
            kick = -kappa * m
            if cfg.recirc_vmax_v:
                kick = np.clip(kick, -cfg.recirc_vmax_v / MEC2_EV, cfg.recirc_vmax_v / MEC2_EV)
            if self.damp:
                kick = kick - self.damp * da
            if cfg.recirc_vmax_v and self.damp:
                kick = np.clip(kick, -cfg.recirc_vmax_v / MEC2_EV, cfg.recirc_vmax_v / MEC2_EV)
            da += kick
            v_fb = float(np.sqrt(np.average((kick * MEC2_EV) ** 2, weights=q[act])))
        if self.periodic:                                # a displacement is defined modulo the loop
            sa = (sa + 0.5 * self.circ) % self.circ - 0.5 * self.circ
        s[act], d[act] = sa, da
        # charge factor of each slice: displaced against undisplaced density, same kernel
        g0 = self._density(ua, q[act], lo, n)
        gd = self._density(ua + sa, q[act], lo, n)
        eg = 1e-4 * g0.max()
        ratio = (ip(ua, gd) + eg) / (ip(ua, g0) + eg) if np.any(sa) else np.ones(len(ua))
        cc = np.ones(len(u))
        cc[act] = np.clip(ratio, 0.0, 3.0)
        self.c[name][set_i] = cc
        self.passes += 1
        # diagnostics (proton-charge weighted, +-4 sigma of the proton line)
        w = q[act]
        sig = np.sqrt(np.average(ua**2, weights=w))
        core = np.abs(ua) <= 4 * sig
        wc = np.where(core, w, 0.0)
        pos = ua + sa
        self.last[name] = dict(
            set=set_i, rms_s_m=float(np.sqrt(np.average(sa**2, weights=w))), max_s_m=float(np.abs(sa).max()),
            mean_s_m=float(np.average(sa, weights=w)),
            rms_dW_ev=float(np.sqrt(np.average(da**2, weights=w)) * MEC2_EV),
            mean_dW_ev=float(np.average(da, weights=w) * MEC2_EV),
            kinetic_ev=float((gamma - 1) * MEC2_EV),
            length_ratio=float(np.sqrt(np.average((pos - np.average(pos, weights=w)) ** 2, weights=w)) / sig),
            rms_sigma_m=float(sig),
            line_error_rms=float(np.sqrt(np.average((cc[act] - 1) ** 2, weights=wc))) if wc.sum() > 0 else 0.0,
            line_error_max=float(np.abs(cc[act] - 1)[core].max()) if core.any() else 0.0,
            ff_peak_v=v_ff_peak, ff_gain=float(gff), fb_rms_v=v_fb, timing_m=float(tau))

    def _quantile_shift(self, ua, sa, q, lo, n, gx):
        """Displacement of each electron from the proton-line position with the same cumulative charge: x - F_p^-1(F_e(x))."""
        x = ua + sa
        fp = np.cumsum(self._grid(ua, q, lo, n))
        fe = np.cumsum(self._grid(x, q, lo, n))
        fp, fe = fp / fp[-1], fe / fe[-1]
        g = gx[:len(fp)]
        fex = np.interp(x, g, fe)
        keep = np.r_[True, np.diff(fp) > 0]             # strictly increasing for the inverse
        return x - np.interp(fex, fp[keep], g[keep])

    def _quantile_shift_periodic(self, ua, sa, q, lo, n, gx):
        """Quantile displacement on the closed loop, with both cumulative charges started at the lowest proton density."""
        Cc = self.circ
        gp = self._grid(ua, q, lo, n)
        cut = gx[int(np.argmin(_smooth(gp, self.cfg.recirc_kernel_m / self.h, True)))]
        yp = (ua - cut) % Cc                             # positions measured from the cut, in [0, C)
        ye = (ua + sa - cut) % Cc
        fp = np.cumsum(self._grid(yp + lo, q, lo, n))
        fe = np.cumsum(self._grid(ye + lo, q, lo, n))
        fp, fe = fp / fp[-1], fe / fe[-1]
        g = gx - lo                                      # node positions from the cut (as in the open-grid version)
        fex = np.interp(ye, g, fe)
        keep = np.r_[True, np.diff(fp) > 0]
        dq = ye - np.interp(fex, fp[keep], g[keep])
        return (dq + 0.5 * Cc) % Cc - 0.5 * Cc

    def describe(self) -> dict:
        return dict(passes=self.passes, bunches=dict(self.last))
