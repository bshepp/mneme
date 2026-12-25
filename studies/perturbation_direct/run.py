"""The runs of README.md, with the direct solver.

usage: run.py study <out.npz> [--jobs N] [--no-port]     # all 5,478 runs, check d, 198 clean starts
       run.py trial <out.npz> [--jobs N]                 # timing, on seeds outside the study
       run.py december <check_a.json> [--jobs N]         # check a
       run.py recheck <out.npz> [--jobs N]               # added after the results: see README.md

Needs only the committed files of studies/direct_steady_states. A run starts
exactly as BETSE starts a phase from an edited saved state: the voltage is
reset, the junction openings are carried over unless the disturbance opens
them, and the first time step is BETSE's own, in which the Anion flux still
uses the pattern's voltage differences and the K+ leak still sees the
pattern's Anion (check b of README.md). A label ending in @clean leaves that
first step out.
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
DIRECT = HERE.parent / "direct_steady_states"
DECEMBER = HERE.parent / "perturbation_second_tissue" / "results.json"
sys.path[:0] = [str(HERE), str(HERE.parent), str(DIRECT)]
import solver  # noqa: E402
from design import CLEAN, clean_runs, depolarised, disturbed, labels, noise_label, port_checked  # noqa: E402

MV = 1e3
SAME_MV = 1.0
# December's label -> this study's label, for the six runs BETSE made of each of nine patterns.
DECEMBER_LABELS = {"ctrl": "ctrl", "noise_s0p5_r1": "noise_s0p5_r1", "noise_s1p0_r1": "noise_s1p0_r1",
                   "noise_s1p0_r2": "noise_s1p0_r2", "erase_f50": "erase_depol_f50",
                   "erase_f100": "erase_depol"}
TRIAL_PATTERNS = ("A", "new21", "new25")
TRIAL_LABELS = ([noise_label(s, 101) for s in (1.0, 2.0)]
                + [f"erase_{h}_{k}_r101" for h in ("depol", "pol") for k in ("shuffle", "scatter")])
_shared = None


def direct_analysis():
    """analyze.py of studies/direct_steady_states, loaded by path: this study has its own."""
    spec = importlib.util.spec_from_file_location("direct_steady_states_analyze", DIRECT / "analyze.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def patterns(t):
    """The 33 patterns as the solver's steady states, most often reached first."""
    an = direct_analysis()
    data = an.load(DIRECT / "starts.npz")
    names = an.name_groups(data["v_mV"], an.references())
    table = json.loads((DIRECT / "results.json").read_text(encoding="utf-8"))["table"]
    out = []
    for row in table:
        y = solver.newton(t, data["anion"][np.flatnonzero(names == row["pattern"])[0]])
        out.append(dict(name=row["pattern"], starts=row["starts"], y=y, depol=depolarised(y[:t.n])))
    return out


def shared():
    global _shared
    if _shared is None:
        t = solver.Tissue()
        _shared = t, patterns(t)
    return _shared


def worst(t, a, b):
    return float(np.abs(a[:t.n] - b[:t.n]).max() * MV)


def follow(k, label, port):
    """One run: where pattern k ends after the disturbance `label`."""
    t, known = shared()
    p = known[k]
    v0, c0, g0 = solver.split(t, p["y"])
    clean = label.endswith(CLEAN)
    c, opened = disturbed(c0, p["depol"], label.removesuffix(CLEAN))
    start = solver.begin(t, c, None if opened else g0)
    carried = {} if clean else dict(dv=v0[t.j] - v0[t.i], seen=c0)
    r = dict(k=k, label=label, v=np.full(t.n, np.nan), c=np.full(t.n, np.nan), slowest=np.nan,
             seconds=np.nan, port_gap=np.nan, failed=False,
             displaced=worst(t, solver.rest(t, c), p["y"]), displaced_30s=np.nan)
    clock = time.perf_counter()
    try:
        y = start if clean else solver.march(t, start, 1, **carried)
        y = solver.integrate(t, y, 30.0)
        r["displaced_30s"] = worst(t, y, p["y"])
        state, slowest, seconds = solver.settle(t, y)
    except (RuntimeError, np.linalg.LinAlgError, FloatingPointError):
        r["failed"] = True
        state = None
    if state is not None:
        r.update(v=state[:t.n] * MV, c=state[t.n:2 * t.n], slowest=slowest.real, seconds=30.0 + seconds)
        if port:
            steps = int(round(r["seconds"] / t.dt))
            stepped = solver.march(t, start, steps, **carried)
            if worst(t, stepped, state) > SAME_MV:      # still on its way? give it as long again
                stepped = solver.march(t, stepped, steps)
            r["port_gap"] = worst(t, stepped, state)
    r["took"] = time.perf_counter() - clock
    return r


def step_on(k, label, piece=1000.0, limit=200000.0):
    """One run with BETSE's own steps throughout, until it rests.

    BETSE's steps come to rest in a steady state of the equations with its
    time step in the flux (Tissue(lead=dt)), up to 0.24 mV from the
    equations' own. The run ends within 0.01 mV of a stable one.
    """
    t, known = shared()
    resting = solver.Tissue(lead=t.dt)
    p = known[k]
    v0, c0, g0 = solver.split(t, p["y"])
    c, opened = disturbed(c0, p["depol"], label)
    y = solver.begin(t, c, None if opened else g0)
    carried = dict(dv=v0[t.j] - v0[t.i], seen=c0)
    steps, elapsed = int(round(piece / t.dt)), 0.0
    r = dict(k=k, label=label, v=np.full(t.n, np.nan), seconds=np.nan, slowest=np.nan)
    clock = time.perf_counter()
    while elapsed < limit:
        y = solver.march(t, y, steps, **carried)
        carried, elapsed = {}, elapsed + piece
        found = solver.newton(resting, y[t.n:2 * t.n])
        if found is not None and np.abs(found - y)[:t.n].max() < 1e-5:
            slowest = solver.eigenvalues(resting, found)[0]
            if slowest.real < 0:
                r.update(v=found[:t.n] * MV, seconds=elapsed, slowest=slowest.real)
                break
    r["took"] = time.perf_counter() - clock
    return r


def recheck(a):
    """The weakest noise again, with BETSE's own steps, for every pattern that lost a run to it."""
    import analyze

    _, known = shared()
    data = analyze.load(HERE / "runs.npz")
    labels = [str(x) for x in data["labels"]]
    weakest = [noise_label(0.5, seed) for seed in range(1, 11)]
    out = analyze.outcomes(data)
    lost = sorted({int(k) for k, x, o in zip(data["run_pattern"], data["run_label"], out)
                   if labels[x] in weakest and o != "returned"})
    tasks = [(k, x) for k in lost for x in weakest]
    clock = time.perf_counter()
    with ProcessPoolExecutor(a.jobs) as pool:
        rows = list(pool.map(step_on, *zip(*tasks)))
    np.savez_compressed(a.out, run_pattern=np.array([r["k"] for r in rows]),
                        run_label=np.array([r["label"] for r in rows]), v=np.array([r["v"] for r in rows]),
                        **{k: np.array([r[k] for r in rows]) for k in ("seconds", "slowest", "took")})
    print(json.dumps(dict(runs=len(rows), patterns=[known[k]["name"] for k in lost],
                          unresolved=int(sum(np.isnan(r["seconds"]) for r in rows)),
                          wall_s=round(time.perf_counter() - clock, 1)), indent=1))


def run(tasks, jobs, port):
    clock = time.perf_counter()
    with ProcessPoolExecutor(jobs) as pool:
        futures = [pool.submit(follow, k, label, (k, label) in port) for k, label in tasks]
        rows = []
        for f in futures:
            rows.append(f.result())
            if len(rows) % 250 == 0:
                print(f"{len(rows)} of {len(tasks)} after {time.perf_counter() - clock:.0f} s",
                      file=sys.stderr, flush=True)
    return rows, time.perf_counter() - clock


def save(path, rows, wanted):
    t, known = shared()
    v = np.array([r["v"] for r in rows])
    done = np.isfinite(v[:, 0])
    state = np.full(len(rows), -1)
    states_v, states_c = np.zeros((0, t.n)), np.zeros((0, t.n))
    if done.any():      # each distinct end state once
        _, first, back = np.unique(np.round(v[done], 2), axis=0, return_index=True, return_inverse=True)
        state[done] = np.ravel(back)
        states_v, states_c = v[done][first], np.array([r["c"] for r in rows])[done][first]
    np.savez_compressed(
        path, labels=np.array(wanted), run_pattern=np.array([r["k"] for r in rows]),
        run_label=np.array([wanted.index(r["label"]) for r in rows]), state=state,
        states_v=states_v, states_c=states_c,
        **{k: np.array([r[k] for r in rows]) for k in
           ("slowest", "seconds", "port_gap", "failed", "displaced", "displaced_30s", "took")},
        pattern_names=np.array([p["name"] for p in known]),
        pattern_starts=np.array([p["starts"] for p in known]),
        pattern_v=np.array([p["y"][:t.n] * MV for p in known]),
        pattern_c=np.array([p["y"][t.n:2 * t.n] for p in known]),
        pattern_depol=np.array([p["depol"] for p in known]))


def report(rows, wall, jobs):
    took = np.array([r["took"] for r in rows])
    gaps = np.array([r["port_gap"] for r in rows])
    print(json.dumps(dict(
        runs=len(rows), failed=int(sum(r["failed"] for r in rows)),
        unresolved=int(sum(not r["failed"] and np.isnan(r["slowest"]) for r in rows)),
        wall_s=round(wall, 1), jobs=jobs, run_s=dict(mean=round(took.mean(), 2), max=round(took.max(), 1)),
        port_checked=int(np.isfinite(gaps).sum()), port_disagrees=int((gaps > SAME_MV).sum())), indent=1))


def study(a):
    _, known = shared()
    wanted = labels() + clean_runs()
    tasks = [(k, x) for k in range(len(known)) for x in wanted]
    port = set() if a.no_port else {(k, x) for k in range(len(known)) for x in port_checked()}
    rows, wall = run(tasks, a.jobs, port)
    save(a.out, rows, wanted)
    report(rows, wall, a.jobs)


def trial(a):
    _, known = shared()
    index = {p["name"]: k for k, p in enumerate(known)}
    tasks = [(index[p], x) for p in TRIAL_PATTERNS for x in TRIAL_LABELS]
    rows, wall = run(tasks, a.jobs, {x for x in tasks if x[1].endswith("scatter_r101")})
    save(a.out, rows, TRIAL_LABELS)
    report(rows, wall, a.jobs)
    for r in rows:
        print(f"{known[r['k']]['name']:6s} {r['label']:30s} displaced {r['displaced']:6.1f} mV, "
              f"{r['seconds']:8.0f} s followed in {r['took']:5.1f} s, port gap {r['port_gap']:.3f}")


def december(a):
    """Check a: the solver, from its own states, against December's 53 settled BETSE runs."""
    t, known = shared()
    index = {p["name"]: k for k, p in enumerate(known)}
    theirs = json.loads(DECEMBER.read_text(encoding="utf-8"))["runs"]
    runs = {name: r["state"] for name, r in theirs.items() if r.get("state")}
    tasks, names = [], []
    for name in sorted(runs):
        pattern, old = name[len("pert2_"):].split("_", 1)
        tasks.append((index[pattern], DECEMBER_LABELS[old]))
        names.append(name)
    rows, _ = run(tasks, a.jobs, set())
    reference = np.array([p["y"][:t.n] * MV for p in known])
    table = []
    for name, r in zip(names, rows):
        distance = np.abs(reference - r["v"]).max(axis=1)
        ours = known[int(distance.argmin())]["name"] if distance.min() < SAME_MV else None
        table.append(dict(run=name, betse=runs[name], solver=ours, same=ours == runs[name]))
    same = sum(x["same"] for x in table)
    record = dict(runs=len(table), same=same, different=[x for x in table if not x["same"]],
                  passed=len(table) == 53 and same >= 52, table=table)
    a.out.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({k: record[k] for k in ("runs", "same", "different", "passed")}, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(required=True)
    for name, do in (("study", study), ("trial", trial), ("december", december), ("recheck", recheck)):
        s = sub.add_parser(name)
        s.add_argument("out", type=Path)
        s.add_argument("--jobs", type=int, default=4)
        s.set_defaults(do=do)
        if name == "study":
            s.add_argument("--no-port", action="store_true")
    a = ap.parse_args()
    a.do(a)


if __name__ == "__main__":
    main()
