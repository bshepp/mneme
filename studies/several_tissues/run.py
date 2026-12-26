"""Everything the solver does for one tissue: its starts, its patterns, their disturbances.

usage: run.py tissue <tissue.npz> <out.npz> [--jobs N]      # the study, for one tissue
       run.py trial <tissue.npz> <out.npz> [--jobs N]       # timing, on seeds outside the study

The starts are those of studies/direct_steady_states and the disturbances
those of studies/perturbation_direct, made by their own functions; only the
tissue differs. The output holds the runs in the layout of
perturbation_direct/run.py, and the starts under names beginning `start_`.
"""
import argparse
import importlib.util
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
DIRECT, PERTURB = HERE.parent / "direct_steady_states", HERE.parent / "perturbation_direct"


def by_path(name, path):
    """Load a script of another study under a name of its own: each study has a run.py and an analyze.py."""
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


disturbing = by_path("perturbation_direct_run", PERTURB / "run.py")       # also puts the solver on the path
counting = by_path("direct_steady_states_analyze", DIRECT / "analyze.py")
import solver  # noqa: E402
from checks import random_red  # noqa: E402
from design import depolarised, labels, port_checked  # noqa: E402

MV = 1e3
SAME_MV = 1.0
SEEDS = {25: range(1001, 2001), 100: range(2001, 3001)}     # the 2,000 images of the September study
PORTED = 100                                                # of each length, also by BETSE's own steps
TRIAL_SEEDS = {25: range(5001, 5011), 100: range(5001, 5011)}
TRIAL_LABELS = ("ctrl", "noise_s1p0_r101", "erase_depol", "erase_depol_scatter_r101", "erase_pol_shuffle_r101")
_tissue = None


def ready(tissue, known=None):
    """In every worker: the tissue, and for the disturbances its patterns."""
    global _tissue
    _tissue = solver.Tissue(tissue)
    if known is not None:
        disturbing._shared = (_tissue, known)


def start_run(length, seed, port):
    """One random start: the stable state it reaches, and with `port` the same by BETSE's own steps."""
    t = _tissue
    y = solver.begin(t, solver.anion_from_image(t, random_red(length, seed)))
    r = dict(length=length, seed=seed, v=np.full(t.n, np.nan), c=np.full(t.n, np.nan), slowest=np.nan,
             seconds=np.nan, port_gap=np.nan, failed=False)
    clock = time.perf_counter()
    try:
        state, slowest, seconds = solver.settle(t, y)
    except (RuntimeError, np.linalg.LinAlgError, FloatingPointError):
        r["failed"], state = True, None
    if state is not None:
        r.update(v=state[:t.n] * MV, c=state[t.n:2 * t.n], slowest=slowest.real, seconds=seconds)
        if port:
            steps = int(round(seconds / t.dt))
            stepped = solver.march(t, y, steps)
            if np.abs(stepped[:t.n] - state[:t.n]).max() * MV > SAME_MV:    # as in check d: as long again, once
                stepped = solver.march(t, stepped, steps)
            r["port_gap"] = float(np.abs(stepped[:t.n] - state[:t.n]).max() * MV)
    r["took"] = time.perf_counter() - clock
    return r


def disturbed_run(k, label, port):
    return disturbing.follow(k, label, port)


def patterns(t, v, c):
    """The distinct stable, non-uniform states among the rows of v (mV), most often reached first.

    Each is the exact steady state found from the first start that reached it.
    """
    ok = np.isfinite(v[:, 0]) & (np.ptp(np.nan_to_num(v), axis=1) >= SAME_MV)
    rows = np.flatnonzero(ok)
    of = counting.group(v[rows], SAME_MV)
    _, first, counts = np.unique(of, return_index=True, return_counts=True)
    order = np.lexsort((first, -counts))
    known = []
    for rank, g in enumerate(order):
        y = solver.newton(t, c[rows[first[g]]])
        known.append(dict(name=f"p{rank + 1:02d}", starts=int(counts[g]), y=y, depol=depolarised(y[:t.n])))
    return known


def in_pool(function, tasks, jobs, tissue, known, what):
    clock = time.perf_counter()
    with ProcessPoolExecutor(jobs, initializer=ready, initargs=(tissue, known)) as pool:
        futures = [pool.submit(function, *x) for x in tasks]
        rows = []
        for f in futures:
            rows.append(f.result())
            if len(rows) % 250 == 0:
                print(f"{what}: {len(rows)} of {len(tasks)} after {time.perf_counter() - clock:.0f} s",
                      file=sys.stderr, flush=True)
    return rows, time.perf_counter() - clock


def compact(v):
    """(distinct rows, index of each row among them); rows that are not finite get -1."""
    done = np.isfinite(v[:, 0])
    index = np.full(len(v), -1)
    if not done.any():
        return np.zeros((0, v.shape[1])), index
    _, first, back = np.unique(np.round(v[done], 2), axis=0, return_index=True, return_inverse=True)
    index[done] = np.ravel(back)
    return v[done][first], index


def study(a, seeds=SEEDS, ported=PORTED, wanted=None, port_labels=None):
    ready(a.tissue)
    t = _tissue
    plan = [(length, s, k < ported) for length, chosen in seeds.items() for k, s in enumerate(chosen)]
    starts, starts_wall = in_pool(start_run, plan, a.jobs, a.tissue, None, "starts")
    v, c = np.array([r["v"] for r in starts]), np.array([r["c"] for r in starts])
    known = patterns(t, v, c)
    print(f"{len(known)} patterns", file=sys.stderr, flush=True)

    wanted = labels() if wanted is None else list(wanted)
    port_labels = set(port_checked() if port_labels is None else port_labels)
    tasks = [(k, x, x in port_labels) for k in range(len(known)) for x in wanted]
    ready(a.tissue, known)                      # save() reads the tissue and its patterns here
    rows, runs_wall = in_pool(disturbed_run, tasks, a.jobs, a.tissue, known, "runs")
    disturbing.save(a.out, rows, wanted)
    with np.load(a.out) as f:
        out = {k: f[k] for k in f.files}
    states_v, state = compact(v)
    states_c = np.array([c[np.flatnonzero(state == s)[0]] for s in range(len(states_v))]).reshape(-1, t.n)
    out.update(start_length=np.array([r["length"] for r in starts]), start_seed=np.array([r["seed"] for r in starts]),
               start_state=state, start_states_v=states_v, start_states_c=states_c,
               **{f"start_{k}": np.array([r[k] for r in starts])
                  for k in ("slowest", "seconds", "port_gap", "failed", "took")},
               cells=np.array(t.n), junctions=np.array(t.m))
    np.savez_compressed(a.out, **out)
    gaps, run_gaps = out["start_port_gap"], out["port_gap"]
    print(json.dumps(dict(
        cells=int(t.n), starts=len(starts), starts_unresolved=int(np.isnan(out["start_slowest"]).sum()),
        patterns=len(known), pattern_starts=[p["starts"] for p in known], runs=len(rows),
        runs_failed=int(sum(r["failed"] for r in rows)),
        runs_unresolved=int(sum(not r["failed"] and np.isnan(r["slowest"]) for r in rows)),
        port=dict(starts=int(np.isfinite(gaps).sum()), starts_disagree=int((gaps > SAME_MV).sum()),
                  runs=int(np.isfinite(run_gaps).sum()), runs_disagree=int((run_gaps > SAME_MV).sum())),
        wall_s=dict(starts=round(starts_wall, 1), runs=round(runs_wall, 1)), jobs=a.jobs), indent=1))


def trial(a):
    study(a, seeds=TRIAL_SEEDS, ported=1, wanted=TRIAL_LABELS, port_labels=("erase_depol",))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(required=True)
    for name, do in (("tissue", study), ("trial", trial)):
        s = sub.add_parser(name)
        s.add_argument("tissue", type=Path)
        s.add_argument("out", type=Path)
        s.add_argument("--jobs", type=int, default=4)
        s.set_defaults(do=do)
    a = ap.parse_args()
    a.do(a)


if __name__ == "__main__":
    main()
