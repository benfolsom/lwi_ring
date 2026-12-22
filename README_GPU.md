# Running lwi_ring on an NVIDIA GPU (CuPy)

The CUDA backend moves the PIC kernels (deposit, FFT field solve, gather, Boris push) to the GPU. Everything else (collimation,
wall feedback, dynamic electron columns, lattice, diagnostics) stays in NumPy/Numba on one CPU core, so the CPU speed still matters
(see "Expected speed-up" below).

## 1. Install (Ubuntu 22.04/24.04, no GUI needed)

```bash
nvidia-smi                                   # driver installed; note the "CUDA Version" (the driver's maximum, e.g. 12.4)
git clone --branch v0.12.5 https://github.com/benfolsom/LW_integrator
git clone --branch v0.6.1  https://github.com/benfolsom/lwi_ring
python3 -m venv ~/lwi-venv && . ~/lwi-venv/bin/activate      # Python 3.10, 3.11 or 3.12
pip install -U pip
pip install -r lwi_ring/requirements_gpu.txt                 # numpy, scipy, numba, cupy-cuda12x[ctk]
python -c "import cupy; print(cupy.cuda.runtime.getDeviceCount(), cupy.cuda.runtime.runtimeGetVersion())"
```

* `cupy-cuda12x` needs a driver that supports CUDA 12 (driver 525 or later). For an older driver (CUDA 11) replace it with
  `cupy-cuda11x[ctk]`; for CUDA 13 use `cupy-cuda13x[ctk]`. Install only one CuPy wheel: the backend refuses to start if two are present
  or if the wheel does not match the detected toolkit.
* The `[ctk]` extra installs the CUDA runtime, cuFFT and NVRTC libraries from pip, so only the NVIDIA driver is needed. The kernels are
  compiled at run time by NVRTC; a first-call delay of a few seconds is normal.

Then, in every shell that runs jobs:

```bash
. ~/lwi-venv/bin/activate
export PYTHONPATH=$PWD/lwi_ring/src:$PWD/LW_integrator     # the two clones (run from the directory that holds them)
export LWI_RING_OUT=$HOME/ring_out                          # outputs and the Numba cache go here (set before python starts)
export OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1
mkdir -p $LWI_RING_OUT
```

## 2. Validate first (a few minutes)

```bash
cd lwi_ring
python validate_gpu.py --backend cupy --precision float32
```

It runs a short case on the CPU in float64 and on the GPU in float32, compares emittance, losses, ellipticity and centroid against
tolerances measured on Apple-GPU float32 runs, and prints a PASS/FAIL table with timings. Send back the printed table.

## 3. Running a job

A job is a JSON file of `Config` fields. For the GPU it must contain `"backend": "cupy"` and `"precision": "float32"` (`precision` is
accepted only with `cupy`; use `"float64"` for double precision, which is slow on GeForce/RTX cards). Example:
`examples/test_job_gpu.json`.

```bash
cd lwi_ring
nohup python -m lwi_ring.studyrun examples/test_job_gpu.json test_job_gpu --shape --stop-growth=0.5 > test_job_gpu.log 2>&1 &
```

Output goes to `$LWI_RING_OUT/<NAME>/` (an existing directory of that name is replaced). `--stop-growth=0.5` ends the run if the 4-D
emittance grows by 50%. Progress is in `$LWI_RING_OUT/<NAME>/progress.json` and in the log. `key=value` overrides after the name
are accepted, e.g. `turns=5`. A 24 GB card is ample (the largest configurations need a few GB), and several jobs can share one GPU
(see "Several jobs side by side" below).

### Longer job: leading configuration at 8x resolution

`examples/leading_8x_q838_s1024.json` is the leading 400 MeV configuration at 8 times the standard macroparticles (524 288 per bunch),
tunes 8.38 and 1 024 steps per turn, for 100 turns. It checks whether the low emittance growth and the small halo hold at higher
resolution. Run it like the test job, under its own name:

```bash
nohup python -m lwi_ring.studyrun examples/leading_8x_q838_s1024.json leading_8x --shape --stop-growth=0.5 > leading_8x.log 2>&1 &
```

After about an hour, send the last lines of the log (they give seconds per step and the remaining-time estimate). When it finishes,
send the files listed in section 4. It can be stopped and restarted from the beginning without harm.

### Energy-ramp job: leading configuration, 400 to 1500 MeV

`examples/ramp_leading_1x_q838_s1024.json` ramps the leading configuration (recycled streams, wall strips, column ends, collimation) from
400 to 1500 MeV in about 500 turns (520 turns in all, the last ones at constant energy), with the compensation fraction scaled with energy to hold the
residual space-charge tune shift, the column size shrinking adiabatically, an RF voltage that rises as needed (minimum-phase programme)
and the strip gains and foil physics following the energy. It runs like the other jobs:

```bash
nohup python -m lwi_ring.studyrun examples/ramp_leading_1x_q838_s1024.json ramp_leading_1x --shape --stop-growth=0.5 > ramp_leading_1x.log 2>&1 &
```

The log's seconds per step give the run time (the job has 532 480 steps). `turns.json` carries a `ramp` entry per turn (energy, tunes,
compensation, electron energy) and `electrons.recycle.transport_lag_steps` (constant if the recycling timing holds).

### Energy-ramp job with a programmed RF voltage

In the first ramp run the minimum-phase programme kept the voltage at its 1 MV base until the synchronous phase reached 35 degrees,
so the bucket shrank around the beam and about half of it was lost from the bucket within 20 turns; the momentum spread then grew to
10% and the transverse emittance followed. `examples/ramp_leading_1x_q838_s1024_rftable.json` is the same job with only the RF
changed: `rf_programme` "table" with a voltage table (41 rows, `rf_voltage_table`) that raises the bucket area to 1.6 times its
injection value over the first 40 turns and then holds it. The voltage peaks at about 6.9 MV and the synchronous phase stays at or
below 35 degrees. In a one-dimensional check with the package's own RF model, which reproduces the first run's loss from the bucket,
no particle leaves the bucket after turn 20. The injected beam is the same as before. Run it under a new name:

```bash
nohup python -m lwi_ring.studyrun examples/ramp_leading_1x_q838_s1024_rftable.json ramp_leading_1x_rftable --shape --stop-growth=0.5 > ramp_leading_1x_rftable.log 2>&1 &
```

It has the same 532 480 steps as the first ramp job (about 3.8 days at 0.6 s per step with version 0.3.0; version 0.4.1 should need roughly a quarter of that). In `turns.json`, the `longitudinal` entry's
`outside_separatrix_fraction` should stay near zero, and `ramp.rf_voltage_v` follows the table.

### Energy-ramp job with a smaller bucket margin (optional)

`examples/ramp_leading_1x_q838_s1024_rftable13.json` is the programmed-RF ramp job with a voltage table that raises the bucket area
to 1.3 times its injection value instead of 1.6 (peak voltage about 6.2 MV instead of 6.9 MV). In the one-dimensional check 0.1-0.4%
of the beam ends outside the bucket. It shows how sensitive the transverse result is to the RF margin. Run it under its own name:

```bash
nohup python -m lwi_ring.studyrun examples/ramp_leading_1x_q838_s1024_rftable13.json ramp_leading_1x_rftable13 --shape --stop-growth=0.5 > ramp_leading_1x_rftable13.log 2>&1 &
```

### Leading configuration at 4x resolution, two step sizes

`examples/leading_4x_q838_s1024.json` and `examples/leading_4x_q838_s2048.json` are the 8x job with 262 144 macroparticles per
bunch, at 1 024 and 2 048 steps per turn, for 100 turns. In the 8x run the emittance growth (0.0048% per turn) matched that of the
integrator without beam at the same step size, so it was numerical. Halving the step should reduce it to about 0.0026% per turn if
the beam adds nothing. Run them under their own names:

```bash
nohup python -m lwi_ring.studyrun examples/leading_4x_q838_s1024.json leading_4x_s1024 --shape --stop-growth=0.5 > leading_4x_s1024.log 2>&1 &
nohup python -m lwi_ring.studyrun examples/leading_4x_q838_s2048.json leading_4x_s2048 --shape --stop-growth=0.5 > leading_4x_s2048.log 2>&1 &
```

They have 102 400 and 204 800 steps; with version 0.3.0, at about 3.5 s per step, that was about 4 and 8 days; version 0.4.1 should need roughly a quarter of that. The log gives the actual figure after an hour.

### Real-arc ring at full intensity with second-harmonic RF (version 0.6.1)

These jobs use the ring with real arcs: 24 cells of a 17.5 m solenoid column and a 6.09 m combined-function arc, 566 m in all,
tunes 7.38, at the full population of 1.55×10^15 protons in two bunches, with dynamic electron columns, recycling, wall feedback and
collimation, ramping from 400 MeV towards 2 GeV (the jobs end long before the top of the ramp). The RF has a second harmonic and
a voltage table that keep the momentum spread low; this is the best case found so far. They need version 0.6.1 of `lwi_ring`
(`git fetch --tags && git checkout v0.6.1` in an existing clone) and version 0.12.5 of the LW Integrator. Every command below
writes the particle coordinates every 50 turns (`--dump-every=50`, about 7 MB per dump at 65 536 particles per bunch) and a
checkpoint every 10 turns (`--checkpoint-every=10`, see "Interrupted jobs").

**First, the 10-turn check (under an hour).** It is the reference job on the GPU in float32:

```bash
nohup python -m lwi_ring.studyrun examples/arc_ah2_smoke.json arc_ah2_smoke --shape --stop-growth=1.5 --dump-every=5 > arc_ah2_smoke.log 2>&1 &
```

The same job on a CPU in float64 gives, in the line for turn 10 of `m2diag.jsonl`: `emit4d_betatron_m` 1.0040e-04,
`mode_emit_m` [1.4787e-04, 1.4990e-04], `delta_rms` 2.0110e-03, `alive_fraction` 1.0. Agreement within about 1% means the GPU
path and float32 are fine for these jobs; send the log and `m2diag.jsonl` either way before starting the others.

**Then the batch**, side by side (see "Several jobs side by side"; each needs its own `--out-root`), in this order of priority:

| Priority | Example | What it checks | Turns | Steps | Time (at 0.3 s per step) |
|---|---|---|---|---|---|
| 1 | `arc_ah2_full.json` | the same job as on our CPU (float64), for 400 turns: float32 over a long run | 400 | 204 800 | about 17 h |
| 2 | `arc_ah2_8x.json` | 8 times the macroparticles (524 288 per bunch): losses resolved 8 times more finely, and whether the slow growth holds | 400 | 204 800 | several days (slower per step) |
| 3 | `arc_ah2_int050.json`, `arc_ah2_int075.json`, `arc_ah2_int125.json` | 0.5, 0.75 and 1.25 times the intensity (compensation scaled with it) | 400 | 204 800 | about 17 h each |

```bash
for J in arc_ah2_full arc_ah2_8x arc_ah2_int050 arc_ah2_int075 arc_ah2_int125; do
  nohup python -m lwi_ring.studyrun examples/$J.json $J --out-root=$LWI_RING_OUT/${J}_root --shape --stop-growth=1.5 --dump-every=50 --checkpoint-every=10 > $J.log 2>&1 &
done
```

Start only as many as there are free cores (one job per core, leaving one or two for the system), in the order of the loop;
start the rest as jobs finish. The arc transport runs on the CPU (compiled, threaded by Numba): with several jobs side by side keep
`NUMBA_NUM_THREADS=1` as above. The CPU work grows with the number of macroparticles, so the 8x job is several times slower per
step than the others; the log gives its own estimate after the first hour. For these jobs, send the `dumps/` folders as well
(gzip them).

**Interrupted jobs.** If the machine restarts or a job is stopped, run the same command again with `--resume` added (same
example, name, `--out-root` and options). The job continues from its last checkpoint (at most 10 turns lost) and gives the same
result as an uninterrupted run with checkpoints. `checkpoint.json` in the job's folder gives the turn of the last checkpoint.

The version 0.6.0 jobs (`arc_za_*.json`, `arc_g3b_full.json`) stay in `examples/` but are superseded by these; the two jobs
with compensation 1.05 were removed (the CPU runs settled them).

### Several jobs side by side

Each job runs mostly on one CPU core, and the GPU is busy for less than a tenth of each step, so several jobs can run at once, all
with `"backend": "cupy"` on the same GPU. Each job locks its output root, so a second job with the same root stops at once (exit 1,
`BlockingIOError` in its log). Give every job its own root with `--out-root=`; its files are then in `$LWI_RING_OUT/<NAME>_root/<NAME>/`:

```bash
nohup python -m lwi_ring.studyrun examples/leading_4x_q838_s2048.json leading_4x_s2048 --out-root=$LWI_RING_OUT/leading_4x_s2048_root --shape --stop-growth=0.5 > leading_4x_s2048.log 2>&1 &
nohup python -m lwi_ring.studyrun examples/ramp_leading_1x_q838_s1024_rftable.json ramp_leading_1x_rftable --out-root=$LWI_RING_OUT/ramp_leading_1x_rftable_root --shape --stop-growth=0.5 > ramp_leading_1x_rftable.log 2>&1 &
```

A job already running without `--out-root` keeps the default root; leave it running. Run at most one job per free CPU core,
leaving one or two cores for the system: on a 6-core machine, four jobs. More threads per job do not help (the CPU work is
single-threaded), so keep `OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1`. Jobs sharing the machine may each run a few per cent slower; compare
the seconds per step in the logs after the first hour. `nvidia-smi` lists the jobs and their GPU memory.

## 4. Files to send back (from `$LWI_RING_OUT/<NAME>/`)

| File | Send |
|---|---|
| `m2diag.jsonl`, `turns.json`, `summary.json`, `provenance.json`, `progress.json`, `stop.json` (if present) | yes |
| `wallfb.jsonl`, `collimation_summary.json`, `collimation.jsonl` | yes |
| the log (`<NAME>.log`) and the output of `nvidia-smi` | yes |
| `boundary.jsonl` | only if asked (large; gzip it) |
| `final_particles.npz` and other `*.npz` | no |

## 5. Expected speed-up

On an Apple M5 GPU (MLX backend) only about 5% of a step of the largest configurations is GPU kernel time; the rest is single-threaded
CPU work (collimation, wall feedback, dynamic electron columns). A faster GPU therefore changes the run time by a few per cent at most,
and a faster CPU core helps more. Several jobs can run side by side, one per CPU core, sharing the GPU (see "Several jobs side by side").
