"""The coupling sweep of README.md with the direct solver.

usage: sweep.py run <tissue.npz> <out.npz> [--jobs N] [--values D1,G3]   # all 18 values, or those named
       sweep.py merge <out.npz> <part.npz> [<part.npz> ...]   # the parts of one tissue, run as separate jobs
       sweep.py trial <tissue.npz> <out.npz> [--jobs N] [--values D3,G0.3]   # timing, on seeds outside the study
       sweep.py onset <tissue.npz> [<tissue.npz> ...]     # where the uniform state loses stability
       sweep.py sample <dir with the tissues' results> <sample.json> [--per 5]   # oscillating starts to follow again
       sweep.py betse-form <sample.json> <out.npz> [--jobs N]   # those starts with BETSE's time step in the equations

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
SETTLED, OSCILLATING, UNRESOLVED, FAILED = 0, 1, 2, 3
CYCLE_SPAN_S, CYCLE_SPANS, CYCLE_MV, CYCLE_SAME = 2e4, 3, 1.0, 0.01     # README.md, "Starts that oscillate"
TISSUE_FILES = {"september": HERE.parent / "direct_steady_states" / "tissue_september.npz",
                **{f"T{k}": HERE.parent / "several_tissues" / "tissues" / f"T{k}.npz" for k in range(1, 6)}}
_tissues = {}


def values():
    return [("D", f) for f in ANION] + [("G", f) for f in IONIC]


def tissue_at(path, kind, factor, lead=False):
    """The tissue with one constant multiplied by `factor`; with `lead`, in BETSE's form of the equations."""
    key = (str(path), kind, factor, lead)
    if key not in _tissues:
        base = solver.Tissue(path)
        change = dict(D=base.D * factor) if kind == "D" else dict(G_gj=base.G_gj * factor)
        if lead:
            change["lead"] = base.dt            # BETSE's time step in the Anion flux: see solver.Tissue
        _tissues[key] = solver.Tissue(path, **change)
    return _tissues[key]


def steady_swing(swings):
    """Whether the last spans show one steady oscillation: each cell's swing (mV) the same from span to span."""
    if len(swings) < CYCLE_SPANS:
        return False
    last = swings[-CYCLE_SPANS:]
    largest = max(x.max() for x in last)
    return bool(min(x.max() for x in last) > CYCLE_MV
                and all(np.abs(a - b).max() <= CYCLE_SAME * largest for a, b in zip(last, last[1:])))


def settle_or_cycle(t, y, close=1e-5, limit=1e6):
    """solver.settle, which also stops at an oscillation that has become steady.

    The integration is settle's own, span for span, so a start that settles
    ends in the same state after the same time. Returns (state, slowest
    eigenvalue, seconds followed, swing): state is None if the start did not
    settle, and swing is then each cell's swing (mV) over the last span if
    the run was stopped as oscillating, or None if it reached the limit.
    """
    elapsed, span, swings = 0.0, 500.0, []
    while elapsed < limit:
        span = min(span, limit - elapsed)
        y, low, high = solver.follow(t, y, span)
        elapsed += span
        swings = swings + [(high - low) * MV] if span == CYCLE_SPAN_S else []
        span = min(1.5 * span, 2e4)
        found = solver.newton(t, y[t.n:2 * t.n])
        if found is not None and np.abs(found - y)[:t.n].max() < close:
            slowest = solver.eigenvalues(t, found)[0]
            if slowest.real < 0:
                return found, slowest, elapsed, None
        if steady_swing(swings):
            return None, None, elapsed, swings[-1]
    return None, None, elapsed, None


def start_run(path, kind, factor, length, seed, port):
    """One random start at one value: the stable state it reaches, or that it oscillates."""
    t = tissue_at(path, kind, factor)
    y = solver.begin(t, solver.anion_from_image(t, random_red(length, seed)))
    r = dict(kind=kind, factor=factor, length=length, seed=seed, v=np.full(t.n, np.nan), slowest=np.nan,
             seconds=np.nan, port_gap=np.nan, port_diverged=False, failed=False, outcome=UNRESOLVED,
             swing=np.nan, swing_cells=0)
    clock = time.perf_counter()
    state = swing = None
    try:
        state, slowest, seconds, swing = settle_or_cycle(t, y)
        r["seconds"] = seconds
    except (RuntimeError, np.linalg.LinAlgError, FloatingPointError):
        r["failed"], r["outcome"] = True, FAILED
    if swing is not None:
        r.update(outcome=OSCILLATING, swing=float(swing.max()), swing_cells=int((swing > CYCLE_MV).sum()))
    if state is not None:
        r.update(v=state[:t.n] * MV, slowest=slowest.real, outcome=SETTLED)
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
           ("factor", "length", "seed", "slowest", "seconds", "port_gap", "port_diverged", "failed", "took",
            "outcome", "swing", "swing_cells")})
    took, gaps = np.array([r["took"] for r in rows]), np.array([r["port_gap"] for r in rows])
    by_value = {f"{kind}{factor:g}": round(float(np.mean([r["took"] for r in rows
                                                          if (r["kind"], r["factor"]) == (kind, factor)])), 1)
                for kind, factor in chosen}
    print(json.dumps(dict(
        starts=len(rows), failed=int(sum(r["failed"] for r in rows)),
        oscillating=int(sum(r["outcome"] == OSCILLATING for r in rows)),
        unresolved=int(sum(r["outcome"] == UNRESOLVED for r in rows)),
        oscillating_by_value={f"{kind}{factor:g}": int(sum(r["outcome"] == OSCILLATING for r in rows
                                                             if (r["kind"], r["factor"]) == (kind, factor)))
                              for kind, factor in chosen},
        wall_s=round(time.perf_counter() - clock, 1), jobs=a.jobs, start_s=round(float(took.mean()), 2),
        mean_s_by_value=by_value, port_checked=int(np.isfinite(gaps).sum()),
        port_disagrees=int((gaps > SAME_MV).sum()),
        port_diverged=int(sum(r["port_diverged"] for r in rows))), indent=1))


def trial(a):
    run(a, chosen=named(a.values) if a.values else TRIAL_VALUES, seeds=TRIAL_SEEDS, ported=1)


PER_RUN = ("kind", "factor", "length", "seed", "slowest", "seconds", "port_gap", "port_diverged", "failed", "took",
           "outcome", "swing", "swing_cells")


def merge(a):
    """Join the parts of one tissue: every value once, each start's state numbered into one list."""
    parts = []
    for path in a.parts:
        with np.load(path) as f:
            parts.append({k: f[k] for k in f.files})
    if len({int(x["cells"]) for x in parts}) != 1:
        raise SystemExit("the parts are of different tissues")
    seen = [(str(k), float(f)) for x in parts for k, f in sorted(set(zip(x["kind"], x["factor"])))]
    if len(seen) != len(set(seen)):
        raise SystemExit("a value is in more than one part")
    offsets = np.cumsum([0] + [len(x["states_v"]) for x in parts[:-1]])
    state = np.concatenate([np.where(x["state"] >= 0, x["state"] + off, -1) for x, off in zip(parts, offsets)])
    np.savez_compressed(a.out, state=state, states_v=np.concatenate([x["states_v"] for x in parts]),
                        cells=parts[0]["cells"], **{k: np.concatenate([x[k] for x in parts]) for k in PER_RUN})
    print(f"{len(state)} starts at {len(seen)} values in {a.out}")


def sample(a):
    """The first few oscillating starts at every value of every tissue, for `betse-form` to follow again."""
    rows = []
    for name in TISSUE_FILES:
        if not (a.runs / f"{name}.npz").exists():
            continue
        with np.load(a.runs / f"{name}.npz") as f:
            x = {k: f[k] for k in ("kind", "factor", "length", "seed", "outcome", "swing")}
        for kind, factor in values():
            pick = np.flatnonzero((x["kind"] == kind) & (x["factor"] == factor) & (x["outcome"] == OSCILLATING))
            rows += [dict(tissue=name, kind=kind, factor=factor, length=int(x["length"][k]), seed=int(x["seed"][k]),
                          swing_mV=float(x["swing"][k])) for k in pick[:a.per]]
    a.out.write_text(json.dumps(rows, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"{len(rows)} oscillating starts in {a.out}")


def form_run(tissue, kind, factor, length, seed):
    """One start followed in BETSE's form of the equations, by the rule of the study's runs."""
    t = tissue_at(TISSUE_FILES[tissue], kind, factor, lead=True)
    y = solver.begin(t, solver.anion_from_image(t, random_red(length, seed)))
    r = dict(outcome=UNRESOLVED, swing=np.nan, swing_cells=0, seconds=np.nan, range_mV=np.nan)
    try:
        state, _, r["seconds"], swing = settle_or_cycle(t, y)
    except (RuntimeError, np.linalg.LinAlgError, FloatingPointError):
        return dict(r, outcome=FAILED)
    if swing is not None:
        r.update(outcome=OSCILLATING, swing=float(swing.max()), swing_cells=int((swing > CYCLE_MV).sum()))
    if state is not None:
        r.update(outcome=SETTLED, range_mV=float(np.ptp(state[:t.n]) * MV))
    return r


def betse_form(a):
    plan = json.loads(a.sample.read_text(encoding="utf-8"))
    clock = time.perf_counter()
    with ProcessPoolExecutor(a.jobs) as pool:
        rows = list(pool.map(form_run, *zip(*[(x["tissue"], x["kind"], x["factor"], x["length"], x["seed"])
                                              for x in plan])))
    np.savez_compressed(
        a.out, **{k: np.array([x[k] for x in plan]) for k in ("tissue", "kind", "factor", "length", "seed")},
        plain_swing=np.array([x["swing_mV"] for x in plan]),
        **{k: np.array([r[k] for r in rows]) for k in ("outcome", "swing", "swing_cells", "seconds", "range_mV")})
    print(json.dumps(dict(starts=len(rows), wall_s=round(time.perf_counter() - clock, 1),
                          **{name: int(sum(r["outcome"] == code for r in rows)) for name, code in
                             (("settled", SETTLED), ("oscillating", OSCILLATING), ("unresolved", UNRESOLVED),
                              ("failed", FAILED))}), indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(required=True)
    for name, do in (("run", run), ("trial", trial)):
        s = sub.add_parser(name)
        s.add_argument("tissue", type=Path)
        s.add_argument("out", type=Path)
        s.add_argument("--jobs", type=int, default=4)
        s.add_argument("--values", help="comma-separated, such as D1,G3; default all 18 (run) or five (trial)")
        s.set_defaults(do=do)
    m = sub.add_parser("merge")
    m.add_argument("out", type=Path)
    m.add_argument("parts", type=Path, nargs="+")
    m.set_defaults(do=merge)
    o = sub.add_parser("onset")
    o.add_argument("tissues", type=Path, nargs="+")
    o.set_defaults(do=onset)
    c = sub.add_parser("sample")
    c.add_argument("runs", type=Path)
    c.add_argument("out", type=Path)
    c.add_argument("--per", type=int, default=5)
    c.set_defaults(do=sample)
    b = sub.add_parser("betse-form")
    b.add_argument("sample", type=Path)
    b.add_argument("out", type=Path)
    b.add_argument("--jobs", type=int, default=4)
    b.set_defaults(do=betse_form)
    a = ap.parse_args()
    a.do(a)


if __name__ == "__main__":
    main()
