#!/usr/bin/env python
"""The second-harmonic RF jobs on the GPU in one command: check, batch, results (README_GPU, section 3a).

usage:  python run_ah2_batch.py [--jobs N] [--out DIR]

Run from the lwi_ring folder with the virtual environment active (README_GPU section 1); the LW Integrator clone must sit next to
this one. It

1. runs the 10-turn check (examples/arc_ah2_smoke.json, under an hour) and compares turn 10 with the CPU float64 reference; if
   the check fails it packs the results and stops;
2. runs the twelve jobs of the batch, N at a time (default: the number of CPU cores minus 2), each with checkpoints and
   a share of the free cores as CPU threads (at most 4 per job; --threads sets it);
3. packs everything to send back into DIR/RESULTS_ah2.tar.gz.

Run it again after a restart or an interruption: finished jobs are skipped, interrupted ones continue from their last checkpoint.
Outputs go to DIR (default $LWI_RING_OUT, else ~/ring_out); the progress is in DIR/batch_status.txt.

--extra KEY=VALUE (repeatable) and --skip-check are for testing the script itself, e.g. on a CPU.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import tarfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
SMOKE = "arc_ah2_smoke"
# Started in this order; the two 8x jobs, the longest, first.
BATCH = ["arc_ah2_8x", "arc_agh2_8x", "arc_ah2_full", "arc_agh2_full", "arc_ah2_int050", "arc_ah2_int075", "arc_ah2_int125",
         "arc_ah2_seed711", "arc_ah2_seed712", "arc_ah2_4x", "arc_ah2_f090", "arc_ah2_f100"]
OPTIONS = ["--shape", "--stop-growth=1.5", "--checkpoint-every=10"]
DUMP_EVERY = {SMOKE: 5}                                   # all others 50
# Turn 10 of the same job on a CPU in float64 (lwi_ring 0.6.0+, Apple M5): emit4d_betatron_m, mode_emit_m, delta_rms.
REFERENCE = {"turn": 10, "emit4d_betatron_m": 1.0040012897198999e-04,
             "mode_emit_m": [1.4786752943488933e-04, 1.4989887960070570e-04], "delta_rms": 2.0110263132444624e-03}
TOLERANCE = 0.02                                          # relative; float32 against float64 agreed within 1% on earlier jobs
SEND = {"m2diag.jsonl", "turns.json", "summary.json", "provenance.json", "progress.json", "stop.json", "abort.json",
        "wallfb.jsonl", "collimation_summary.json", "collimation.jsonl", "checkpoint.json"}


def MAX_JOBS_BY_MEMORY() -> int:
    """One job per 2 GB of RAM after 4 GB for the system (measured: about 1.3 GB per 1x job, 2.2 GB per 8x job)."""
    try:
        total_gb = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30
    except (ValueError, OSError, AttributeError):
        return len(BATCH)
    return max(1, int((total_gb - 4) // 2))


def job_dir(out: Path, name: str) -> Path:
    return out / f"{name}_root" / name


def state(out: Path, name: str) -> str:
    d = job_dir(out, name)
    if (d / "summary.json").exists():
        return "aborted" if (d / "abort.json").exists() else "done"
    return "resumable" if (d / "checkpoint.json").exists() else "new"


def threads(name: str, a) -> int:
    """Numba threads for a job (the arc transport; results do not depend on it): a share of the free cores, at most 4; the 8x jobs,
    the longest, share the cores the others leave, also at most 4 each."""
    if a.threads:
        return a.threads
    free = max(1, (os.cpu_count() or 3) - 2)
    share = max(1, min(4, free // a.jobs))
    if not name.endswith("_8x"):
        return share
    n8 = min(a.jobs, sum(n.endswith("_8x") for n in BATCH))
    return max(share, min(4, share + (free - a.jobs * share) // n8))


def start(out: Path, name: str, extra: list[str], n_threads: int = 1) -> subprocess.Popen:
    resume = state(out, name) == "resumable"
    cmd = [sys.executable, "-m", "lwi_ring.studyrun", str(HERE / "examples" / f"{name}.json"), name, *extra,
           f"--out-root={out / (name + '_root')}", *OPTIONS, f"--dump-every={DUMP_EVERY.get(name, 50)}"] + (["--resume"] if resume else [])
    log = open(out / f"{name}.log", "a")
    log.write(f"\n=== {time.strftime('%Y-%m-%d %H:%M:%S')} {'resume' if resume else 'start'}: {' '.join(cmd)}\n")
    log.flush()
    say(out, f"{'resume' if resume else 'start'} {name} ({n_threads} thread{'s' if n_threads > 1 else ''})")
    return subprocess.Popen(cmd, cwd=HERE, stdout=log, stderr=subprocess.STDOUT, env=dict(ENV, NUMBA_NUM_THREADS=str(n_threads)))


def say(out: Path, text: str) -> None:
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {text}"
    print(line, flush=True)
    with open(out / "batch_status.txt", "a") as f:
        f.write(line + "\n")


def check_smoke(out: Path) -> tuple[bool, str]:
    rows = [json.loads(l) for l in open(job_dir(out, SMOKE) / "m2diag.jsonl") if l.strip()]
    row = next((r for r in rows if r["turn"] == REFERENCE["turn"]), None)
    if row is None:
        return False, f"no row for turn {REFERENCE['turn']} in m2diag.jsonl"
    pairs = [("emit4d_betatron_m", row["emit4d_betatron_m"], REFERENCE["emit4d_betatron_m"]),
             ("mode_emit_m[0]", row["mode_emit_m"][0], REFERENCE["mode_emit_m"][0]),
             ("mode_emit_m[1]", row["mode_emit_m"][1], REFERENCE["mode_emit_m"][1]),
             ("delta_rms", row["delta_rms"], REFERENCE["delta_rms"])]
    text = [f"{k}: {v:.5e} (reference {r:.5e}, {100 * (v / r - 1):+.2f}%)" for k, v, r in pairs]
    ok = all(abs(v / r - 1) <= TOLERANCE for _, v, r in pairs) and row["alive_fraction"] >= 0.999
    text.append(f"alive_fraction: {row['alive_fraction']}")
    return ok, "; ".join(text)


def pack(out: Path) -> Path:
    archive = out / "RESULTS_ah2.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        for name in [SMOKE, *BATCH]:
            d = job_dir(out, name)
            for f in sorted(d.glob("*")) if d.exists() else []:
                if f.name in SEND:
                    tar.add(f, arcname=f"{name}/{f.name}")
            if (d / "dumps").is_dir():
                tar.add(d / "dumps", arcname=f"{name}/dumps")
            if (out / f"{name}.log").exists():
                tar.add(out / f"{name}.log", arcname=f"{name}/{name}.log")
        for f in ("batch_status.txt", "nvidia-smi.txt"):
            if (out / f).exists():
                tar.add(out / f, arcname=f)
    return archive


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--jobs", type=int, default=max(1, min(len(BATCH), (os.cpu_count() or 3) - 2, MAX_JOBS_BY_MEMORY())))
    p.add_argument("--out", type=Path, default=Path(os.environ.get("LWI_RING_OUT", Path.home() / "ring_out")))
    p.add_argument("--threads", type=int, default=0, help="CPU threads per job (default: a share of the free cores, at most 4)")
    p.add_argument("--extra", action="append", default=[], metavar="KEY=VALUE")
    p.add_argument("--skip-check", action="store_true")
    a = p.parse_args()
    out = a.out.expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    global ENV
    ENV = dict(os.environ, LWI_RING_OUT=str(out), OMP_NUM_THREADS="1", NUMBA_NUM_THREADS="1",
               PYTHONPATH=os.pathsep.join([str(HERE / "src"), str(HERE.parent / "LW_integrator"), os.environ.get("PYTHONPATH", "")]))
    try:
        (out / "nvidia-smi.txt").write_text(subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout)
    except OSError:
        pass
    say(out, f"batch: output {out}, {a.jobs} jobs at a time")

    if state(out, SMOKE) != "done":
        code = start(out, SMOKE, a.extra).wait()
        if state(out, SMOKE) != "done":
            say(out, f"the check {SMOKE} did not finish (exit {code}); see {out / (SMOKE + '.log')}")
            say(out, f"send {pack(out)}")
            sys.exit(1)
    ok, text = check_smoke(out)
    say(out, f"check {'PASSED' if ok else 'FAILED'}: {text}")
    if not ok and not a.skip_check:
        say(out, f"stopped before the batch; send {pack(out)}")
        sys.exit(1)

    todo = [n for n in BATCH if state(out, n) != "done"]
    running: dict[str, subprocess.Popen] = {}
    attempts = {n: 0 for n in todo}
    failed = []
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))   # stopping the batch stops its jobs (they keep their checkpoints)
    try:
        run_batch(out, a, todo, running, attempts, failed)
    finally:
        for proc in running.values():
            proc.terminate()
    say(out, f"batch finished{'; failed: ' + ', '.join(failed) if failed else ''}. Send {pack(out)}")


def run_batch(out, a, todo, running, attempts, failed) -> None:
    while todo or running:
        while todo and len(running) < a.jobs:
            n = todo.pop(0)
            attempts[n] += 1
            running[n] = start(out, n, a.extra, threads(n, a))
        time.sleep(30)
        for n, proc in list(running.items()):
            if proc.poll() is None:
                continue
            del running[n]
            s = state(out, n)
            if s == "done":
                say(out, f"done {n}: {json.loads((job_dir(out, n) / 'summary.json').read_text()).get('status', '?')}")
            elif s == "resumable" and attempts[n] < 3:
                say(out, f"{n} ended without finishing (exit {proc.returncode}); continuing from its checkpoint")
                todo.insert(0, n)
            else:
                say(out, f"{n} failed (exit {proc.returncode}, {s}); see {out / (n + '.log')}")
                failed.append(n)


ENV: dict = {}

if __name__ == "__main__":
    main()
