"""The coupling sweep of README.md with the direct solver.

usage: sweep.py run <tissue.npz> <out.npz> [--jobs N] [--values D1,G3]   # all 18 values, or those named
       sweep.py trial <tissue.npz> <out.npz> [--jobs N]   # timing, on seeds outside the study
       sweep.py onset <tissue.npz> [<tissue.npz> ...]     # where the uniform state loses stability

A value replaces one constant of the tissue: the Anion's gap-junction
diffusion constant (kind D) or the junctions' ionic conductance (kind G),
each as a multiple of the tissue's own.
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
sys.path[:0] = [str(HERE.parent / "direct_steady_states"), str(HERE.parent)]
import solver  # noqa: E402
from checks import random_red  # noqa: E402

MV = 1e3
SAME_MV = 1.0
ANION = (0.1, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6, 0.8, 1.0, 1.5, 2.0, 3.0, 4.0)
IONIC = (0.1, 0.3, 3.0, 10.0)
SEEDS = {25: range(1001, 1251), 100: range(2001, 2251)}
PORTED = 10                     # of each length at every value, also by BETSE's own steps
TRIAL_SEEDS = {25: range(5001, 5005), 100: range(5001, 5005)}
TRIAL_VALUES = (("D", 0.1), ("D", 0.35), ("D", 1.0), ("D", 4.0), ("G", 10.0))
_tissues = {}


def values():
    return [("D", f) for f in ANION] + [("G", f) for f in IONIC]


def tissue_at(path, kind, factor):
    """The tissue with one constant multiplied by `factor`."""
    key = (str(path), kind, factor)
    if key not in _tissues:
        base = solver.Tissue(path)
        change = dict(D=base.D * factor) if kind == "D" else dict(G_gj=base.G_gj * factor)
        _tissues[key] = solver.Tissue(path, **change)
    return _tissues[key]


def start_run(path, kind, factor, length, seed, port):
    """One random start at one value: the stable state it reaches."""
    t = tissue_at(path, kind, factor)
    y = solver.begin(t, solver.anion_from_image(t, random_red(length, seed)))
    r = dict(kind=kind, factor=factor, length=length, seed=seed, v=np.full(t.n, np.nan), slowest=np.nan,
             seconds=np.nan, port_gap=np.nan, port_diverged=False, failed=False)
    clock = time.perf_counter()
    try:
        state, slowest, seconds = solver.settle(t, y)
    except (RuntimeError, np.linalg.LinAlgError, FloatingPointError):
        r["failed"], state = True, None
    if state is not None:
        r.update(v=state[:t.n] * MV, slowest=slowest.real, seconds=seconds)
        if port:
            steps = int(round(seconds / t.dt))
            stepped = solver.march(t, y, steps)
            if np.abs(stepped[:t.n] - state[:t.n]).max() * MV > SAME_MV:    # as long again, once
                stepped = solver.march(t, stepped, steps)
            gap = float(np.abs(stepped[:t.n] - state[:t.n]).max() * MV)
            # BETSE's explicit steps are unstable at strong ionic coupling: then there is no end state to compare.
            r["port_gap"], r["port_diverged"] = (gap, False) if np.isfinite(gap) else (np.nan, True)
    r["took"] = time.perf_counter() - clock
    return r


def growth(path, factor, kind="D"):
    """(Largest real part among the eigenvalues of the uniform state, how many are above zero)."""
    t = tissue_at(path, kind, factor)
    w = solver.eigenvalues(t, solver.rest(t, np.ones(t.n)))
    return float(w[0].real), int((w.real > 0).sum())


def onset_of(path, low=0.1, high=1.0, tolerance=1e-3):
    """The multiple of the Anion's constant at which the uniform state loses stability, by bisection."""
    if growth(path, low)[0] > 0 or growth(path, high)[0] < 0:
        return None
    while high - low > tolerance:
        middle = 0.5 * (low + high)
        low, high = (low, middle) if growth(path, middle)[0] > 0 else (middle, high)
    return 0.5 * (low + high)


def onset(a):
    record = {}
    for path in a.tissues:
        record[path.stem] = dict(
            onset=onset_of(path),
            uniform_state={f"{kind}{factor:g}": dict(zip(("growth_per_s", "growing_directions"),
                           growth(path, factor, kind))) for kind, factor in values()})
    print(json.dumps(record, indent=1))


def named(text):
    """`D0.4,G3` as [("D", 0.4), ("G", 3.0)]; every name must be a value of the study."""
    known = {f"{kind}{factor:g}": (kind, factor) for kind, factor in values()}
    return [known[name] for name in text.split(",")]


def run(a, chosen=None, seeds=SEEDS, ported=PORTED):
    if chosen is None:
        chosen = named(a.values) if getattr(a, "values", None) else values()
    chosen = list(chosen)
    plan = [(a.tissue, kind, factor, length, s, k < ported)
            for kind, factor in chosen for length, many in seeds.items() for k, s in enumerate(many)]
    clock = time.perf_counter()
    with ProcessPoolExecutor(a.jobs) as pool:
        futures = [pool.submit(start_run, *x) for x in plan]
        rows = []
        for f in futures:
            rows.append(f.result())
            if len(rows) % 500 == 0:
                last = rows[-1]
                print(f"{len(rows)} of {len(plan)} after {time.perf_counter() - clock:.0f} s "
                      f"(at {last['kind']} x {last['factor']:g})", file=sys.stderr, flush=True)
    v = np.array([r["v"] for r in rows])
    done = np.isfinite(v[:, 0])
    state = np.full(len(rows), -1)
    states = np.zeros((0, v.shape[1]))
    if done.any():                  # each distinct end state once
        _, first, back = np.unique(np.round(v[done], 2), axis=0, return_index=True, return_inverse=True)
        state[done], states = np.ravel(back), v[done][first]
    np.savez_compressed(
        a.out, kind=np.array([r["kind"] for r in rows]), state=state, states_v=states,
        cells=np.array(v.shape[1]),
        **{k: np.array([r[k] for r in rows]) for k in
           ("factor", "length", "seed", "slowest", "seconds", "port_gap", "port_diverged", "failed", "took")})
    took, gaps = np.array([r["took"] for r in rows]), np.array([r["port_gap"] for r in rows])
    by_value = {f"{kind}{factor:g}": round(float(np.mean([r["took"] for r in rows
                                                          if (r["kind"], r["factor"]) == (kind, factor)])), 1)
                for kind, factor in chosen}
    print(json.dumps(dict(
        starts=len(rows), failed=int(sum(r["failed"] for r in rows)), unresolved=int((~done).sum()),
        wall_s=round(time.perf_counter() - clock, 1), jobs=a.jobs, start_s=round(float(took.mean()), 2),
        mean_s_by_value=by_value, port_checked=int(np.isfinite(gaps).sum()),
        port_disagrees=int((gaps > SAME_MV).sum()),
        port_diverged=int(sum(r["port_diverged"] for r in rows))), indent=1))


def trial(a):
    run(a, chosen=TRIAL_VALUES, seeds=TRIAL_SEEDS, ported=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(required=True)
    for name, do in (("run", run), ("trial", trial)):
        s = sub.add_parser(name)
        s.add_argument("tissue", type=Path)
        s.add_argument("out", type=Path)
        s.add_argument("--jobs", type=int, default=4)
        if name == "run":
            s.add_argument("--values", help="comma-separated, such as D1,G3; default all 18")
        s.set_defaults(do=do)
    o = sub.add_parser("onset")
    o.add_argument("tissues", type=Path, nargs="+")
    o.set_defaults(do=onset)
    a = ap.parse_args()
    a.do(a)


if __name__ == "__main__":
    main()
