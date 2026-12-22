# Changelog

## 0.6.3 (2026-12-22)

Seven more jobs in `run_ah2_batch.py` (twelve in all, the two 8x jobs started first): the variant with shorter gaps at the
column ends (`arc_agh2_full.json`, `arc_agh2_8x.json`), two more particle seeds, 4 times the macroparticles, and compensation
0.90 and 1.00 at injection, all with the second-harmonic RF. At most one job per 2 GB of RAM above 4 GB runs at a time.

## 0.6.2 (2026-12-22)

`run_ah2_batch.py` gives each job a share of the free cores as Numba threads for the arc transport (at most 4 per job, two
cores left free in all; `--threads N` sets it). The 8x job of the batch ran about 10% faster with 4 threads than with 1 on an
Apple M5; the results do not depend on the thread count.

## 0.6.1 (2026-12-22)

Checkpoint and restart of `driver.run` (`checkpoint_every=N`, `resume=True`; runner: `lwi-ring-run ... --checkpoint-every=N`,
`--resume`), default off. The whole state carried across turns (particles, dynamic electrons and recycling, wall feedback, RF and
ramp, collimation, lattice errors, column ends, arcs, the runner diagnostics' accumulators and every random generator) is pickled
atomically every N turns; on resume the journals (`*.jsonl`) are cut back to the checkpoint. A restarted run reproduces the
uninterrupted one bit for bit (tests/test_bitid.py::test_checkpoint_restart; also checked on a reduced real-arc, second-harmonic,
ramped configuration, including a kill partway through a turn). A restart refuses a different configuration (except `turns`,
`wall_limit_s`, `cpu_threads`) or different code.
On the MLX backend a restarted run also reproduces the uninterrupted run with checkpoints bit for bit, but writing
checkpoints changes the rounding there (relative 2×10^-9 after the first turn, 3×10^-6 by turn 3 in a reduced real-arc case), so
runs with and without checkpoints differ at round-off level. Not checked on CuPy.

GPU jobs with the second-harmonic RF (`examples/arc_ah2_*.json`, README_GPU "Real-arc ring at full intensity with
second-harmonic RF"): a 10-turn float32 check, the 400-turn job at 1 and 8 times the macroparticles, and an intensity scan at
0.5, 0.75 and 1.25 times the full population, all with checkpoints, run in one command by `run_ah2_batch.py` (the check is compared with the CPU reference
automatically; the batch continues after a restart and packs the results to send back). The jobs with compensation 1.05 (`arc_za_f105.json`,
`arc_g3b_f105.json`) were removed.

## 0.6.0 (2026-12-18)

GPU jobs on the real-arc ring (`examples/arc_*.json`, README_GPU "Real-arc ring at full intensity"): a 10-turn float32 check
against the CPU, a compensation scan (ring average 1.00 and 1.05), an intensity scan at 0.5, 0.75 and 1.25 times the full
population, resolution checks at 4 times the macroparticles and half the step, and the 3 GeV ring at full intensity; all with
particle dumps.

Fix: the per-bunch rows of `turns.json` (rms sizes, centroids, emittances, halo fractions) included lost macroparticles, which keep
their coordinates with population 0, so after any loss they could grow without bound. They now use the survivors only; with no
losses they are unchanged bit for bit. `m2diag.jsonl` was not affected.

Runner diagnostics (`studyrun`; the tracking is unchanged):

- Fix: in a ramp with `ramp_solenoid_follow`, the canonical momenta of the per-turn emittances used the injection solenoid field
  instead of the present one. The 4-D emittance det(Sigma)^(1/4), and so `--stop-growth`, was not affected (the error is a linear
  map of unit determinant); the projected canonical and eigen-emittances were.
- With real arcs, the per-turn rows also give the betatron part of the emittances (linear dispersion D delta removed per particle)
  and the mean and rms momentum deviation.
- `--dump-every=N`: proton coordinates at turn 0 and every N turns (`NAME/dumps/`).
- `ArcOptics.mode_emittances` and the per-turn `mode_emit_m`: the normalised emittances of the two eigenmodes from each
  particle's own action (closed orbit and D delta removed, local eigenvectors, canonical slopes inside the solenoids). Unlike the
  rms of a fixed-time snapshot, which mixes particles at different points of the lattice, they are invariants of the linear
  optics and do not change with the bunch length or position.

Lattice:

- `arc_lattice_cells` (default None): `[[cell index, arc], ...]` replaces the arc of those cells, for dispersion suppressors
  and other insertions (`arcs.arcs_by_cell`). Each arc must still fill `arc_length_m`; the total bending is not checked, and
  `gamma_t` must be set to the new lattice's value (`ArcOptics.gamma_t`).
- `solenoid_cell_scale` (default None): the field of each straight relative to `solenoid_bz_t` (one positive factor per
  straight, polarity kept), for matching insertions. It scales the solenoid body and its hard-edge kicks in the proton
  transport, the linear optics, the mode emittances and the canonical momenta; `Racetrack.field_sign` stays the unit
  polarity. Not available with electron lenses or columns, or with `solenoid_retune`, which assume one field.

Thin kicks:

- `thin_kick_solenoid_rotation` (default True; False is the previous behaviour, which the bit-identity cases pin): the lattice-error and column-end kicks are applied
  at the step midpoint as the kick received at the element and carried along the solenoid helix to the midpoint (rotated
  by the Larmor angle, displaced along the helix) instead of along a straight line. With the solenoid in the half-drifts
  the straight-line correction misdirects each kick by up to the Larmor angle over half a step, differently every turn;
  at 512 steps this heated a zero-current beam with dipole errors by several per cent in 2,000 turns.

RF:

- `rf_locations_m` (default None, the distributed RF as before): thin cavities at these arc positions, sharing the voltage. A
  proton gets its momentum kick at the step midpoint that ends the path from the previous midpoint containing a cavity, so the
  momentum changes at the cavity, with its local dispersion, once per passage (also when a ramp changes the step). With real arcs
  the distributed RF changes every proton's momentum everywhere, where the dispersion is not zero.

Speed:

- `cpu_threads` (CPU backend, default 1): the field solve's FFTs on several SciPy workers, and threaded per-particle gather and
  Boris push (`parallel.py`, the reference kernels' arithmetic); the deposit stays serial. Results do not depend on the thread count.
- The arc transport is compiled (Numba, one particle per iteration, threaded with `cpu_threads`), about 4 times faster on one
  core. It agrees with 0.5.0 to rounding: the library cos/sin differ from NumPy's in the last bit for about 0.1% of the particles.

## 0.5.0 (2026-12-15)

Real arcs and coupling correction (all inert at their defaults; existing results unchanged bit for bit):

- `arc_lattice`: combined-function bends, quadrupoles and thin (optionally rolled) sextupoles in every arc of a periodic solenoid
  lattice (`arcs.py`). Exact linear transport through the magnets inside the half-drifts (chromatic p0/p scaling, dispersion drive,
  |p| conserved), sextupole kicks at their own positions, 4-D matched loading with the dispersion; ramps with the solenoids following
  the rigidity.
- `LinearLattice`: arc sections and the dispersion drive (`delta` argument).
- `skew_trims` and `linear_column_ends`: thin skew-quadrupole trims against the column-end coupling, and the column-end kicks in the
  linear model.
- `studyrun` runs lattice-only cases (no electron columns).

Validation on the Mac: the fast test suite passes; tracked tunes, chromaticity and one-turn maps agree with an independent optics
code (tunes to 10^-7, determinant 1 to 10^-7).

## 0.4.2 (2026-12-01)

Recirculator for the stored electron beam (options `recirc_*`, all inert at their defaults):

- return-line longitudinal space charge, induction correction and fill for the stored electrons (`recirc_long`);
- stored electrons keep their own positions; feedback referenced to the line and damped (`recirc_fb_ref`, `recirc_damp`);
- periodic (closed-loop) return line (`recirc_periodic`);
- review fixes: delayed feedback after losses, empty bunch, per-set reset, voltage limit with gain, refresh of live electron factors.

Validation on the Mac: the fast bit-identity suite and the recirculator test pass; 300 steps of a periodic return-line job on this
version and on the code that first ran it are identical bit for bit.

## 0.4.1 (2026-12-01)

Speed-up: about 1.35 times faster per step than 0.4.0 (leading job at 4x resolution, Mac M5, MLX backend: 0.456 to 0.338 s per step;
about 4.1 times faster than 0.3.0). Results are unchanged bit for bit on the Mac: the fast and slow bit-identity suites pass, and
200 steps of the leading job, as is and with tight apertures and collimators, give identical particle arrays and JSON records before
and after. On other platforms the new kernels agree with the old NumPy code to rounding.

- Numba kernels with NumPy's own operation order: closed-orbit interpolation, lattice searches, the wall-feedback pickup in one
  pass, the magnetic cross products, the out-of-box and collimator crossing tests, the Lorentz factor, the weighted beam centre,
  the solenoid field sign and the lattice-error kicks.
- README_GPU.md: several jobs side by side need one output root each (`--out-root=`); run-time estimates updated.

## 0.4.0 (2026-11-30)

Speed-up: about 2.9 times faster per step (leading job at 4x resolution, Mac M5, MLX backend: 1.39 to 0.48 s per step). Results
are unchanged bit for bit on the Mac: the fast and slow bit-identity suites pass, and 200 steps of the leading job, as is and with
tight apertures and collimators, give identical particle arrays and JSON records before and after. On other platforms the new
kernels agree with the old NumPy code to rounding.

- Lattice lookups by index instead of loops over all straights: straights, solenoid edges, electron regions and kick locations.
- Closed orbit read for the needed columns only; wall test only for particles that can reach the aperture.
- Gamma and Landau terms computed once per step and shared by the push and the impulse ledger.
- Numba kernels (`kernels.py`) for the wall-feedback pickup moments and field powers, particle velocities and grid coordinates.

Energy ramp and new example jobs:

- Energy ramp with recycling and wall-strip feedback; strip gains, collimator physics and recycling timing follow the energy;
  flat ramp allowed; causal strip pickup layout over the ramp; collimation in the many-turn loop.
- Example jobs: leading configuration at 8x and at 4x (1 024 and 2 048 steps per turn), ramp jobs with a tabulated RF voltage
  (`..._rftable.json`, `..._rftable13.json`).
- README_GPU.md: ramp jobs, the 4x jobs and running several jobs side by side.

## 0.3.0

CUDA backend, column ends, collimation, stored electron streams (see the tag message of v0.3.0).
