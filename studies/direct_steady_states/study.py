"""Step 2 of README.md: the known patterns, and many random starts.

usage: study.py known <dir written by export_paths.py>   # questions 1 and 2
       study.py starts <out.npz> --seeds25 1001:2001 --seeds100 2001:3001 [--port N]
       study.py starts <out.npz> --trial                 # timing, seeds outside the study

`starts` needs only the committed tissue file. --port N also follows the
first N starts of each length with BETSE's own steps and records whether
they end in the same state.
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import solver  # noqa: E402
from checks import MV, end, load, random_red, worst  # noqa: E402
from perturbation_second_tissue.design import SOURCES  # noqa: E402

TRIAL_SEEDS = range(5001, 5011)


def follow(length, seed, port):
    """One start: its steady state, and with `port` the same by BETSE's steps."""
    t = solver.Tissue()
    y = solver.begin(t, solver.anion_from_image(t, random_red(length, seed)))
    clock = time.perf_counter()
    state, slowest, seconds = solver.settle(t, y)
    took, gap, port_took = time.perf_counter() - clock, np.nan, np.nan
    if port and state is not None:
        clock = time.perf_counter()
        stepped = solver.march(t, y, int(round(seconds / t.dt)))
        port_took = time.perf_counter() - clock
        gap = worst(t, stepped, state)
    v = np.full(t.n, np.nan) if state is None else state[:t.n] * MV
    c = np.full(t.n, np.nan) if state is None else state[t.n:2 * t.n]
    rate = np.nan if state is None else slowest.real
    return length, seed, v, c, rate, seconds, gap, took, port_took


def starts(a):
    if a.trial:
        plan = [(length, s) for length in (25, 100) for s in TRIAL_SEEDS]
        ported = {(length, s) for length in (25, 100) for s in list(TRIAL_SEEDS)[:2]}
    else:
        chosen = {25: range(*map(int, a.seeds25.split(":"))), 100: range(*map(int, a.seeds100.split(":")))}
        plan = [(length, s) for length, seeds in chosen.items() for s in seeds]
        ported = {(length, s) for length, seeds in chosen.items() for s in list(seeds)[:a.port]}
    clock = time.perf_counter()
    with ProcessPoolExecutor(a.jobs) as pool:
        jobs = [pool.submit(follow, *x, x in ported) for x in plan]
        rows = []
        for j in jobs:
            rows.append(j.result())
            if len(rows) % 100 == 0:
                print(f"{len(rows)} of {len(plan)} after {time.perf_counter() - clock:.0f} s",
                      file=sys.stderr, flush=True)
    names = ("length", "seed", "v_mV", "anion", "slowest", "seconds", "port_gap_mV", "took_s", "port_took_s")
    out = {k: np.array(x) for k, x in zip(names, zip(*rows))}
    np.savez_compressed(a.out, **out)
    took, port_took = out["took_s"], out["port_took_s"][np.isfinite(out["port_took_s"])]
    print(json.dumps(dict(
        starts=len(plan), unresolved=int(np.isnan(out["slowest"]).sum()),
        wall_s=round(time.perf_counter() - clock, 1), jobs=a.jobs,
        integrator_s=dict(mean=round(took.mean(), 2), max=round(took.max(), 2)),
        port_s=dict(runs=len(port_took), mean=round(float(port_took.mean()), 1) if len(port_took) else None),
        port_disagrees=int((out["port_gap_mV"] > 1.0).sum())), indent=1))


def known(a):
    t = solver.Tissue()
    states, rows = {}, {}
    for k, (_, run, phase) in SOURCES.items():
        y = solver.newton(t, load(a.folder, f"{phase}_{run}")["c_end"])
        w = solver.eigenvalues(t, y)
        states[k] = y
        rows[k] = dict(stable=bool(w[0].real < 0), slowest_eigenvalue=float(w[0].real),
                       time_constant_s=float(-1 / w[0].real))
    uniform = solver.eigenvalues(t, solver.rest(t, np.ones(t.n)))
    record = dict(patterns=rows, uniform=dict(
        stable=bool(uniform[0].real < 0), fastest_growth_s=float(1 / uniform[0].real),
        growing_directions=int((uniform.real > 0).sum())))
    # new3 after full erasure, from where BETSE stopped at 12,000 s, both ways.
    y = end(load(a.folder, "sim_cont_pert2_new3_erase_f100"))
    state, slowest, seconds = solver.settle(t, y)
    stepped = solver.march(t, y, int(round(seconds / t.dt)))
    distance = {k: worst(t, state, s) for k, s in states.items()}
    record["new3_erased"] = dict(
        seconds_after_12000=seconds, time_constant_s=float(-1 / slowest.real),
        distance_mV=distance, nearest=min(distance, key=distance.get),
        port_vs_integrator_mV=worst(t, stepped, state))
    (HERE / "known.json").write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(record, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(required=True)
    k = sub.add_parser("known")
    k.add_argument("folder", type=Path)
    k.set_defaults(do=known)
    s = sub.add_parser("starts")
    s.add_argument("out", type=Path)
    s.add_argument("--seeds25", default="1001:2001")
    s.add_argument("--seeds100", default="2001:3001")
    s.add_argument("--port", type=int, default=0)
    s.add_argument("--jobs", type=int, default=4)
    s.add_argument("--trial", action="store_true")
    s.set_defaults(do=starts)
    a = ap.parse_args()
    a.do(a)


if __name__ == "__main__":
    main()
