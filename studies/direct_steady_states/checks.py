"""Step 1 of README.md: checks d to h of the solver against the saved BETSE runs.

usage: checks.py <dir written by export_paths.py> [--jobs N] [--out checks.json]

Checks a, b and c have known answers and are in tests/test_direct_steady_states.py.
"""
import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import solver  # noqa: E402
from perturbation_second_tissue.design import DISTURBANCES, SOURCES  # noqa: E402

MV = 1e3
SAME_MV = 1.0
UNSETTLED = "pert2_new3_erase_f100"


def random_red(length_um, seed, size=500):
    """The red channel of the bitmap that studies/basins makes for this start."""
    from scipy.ndimage import gaussian_filter
    u = gaussian_filter(np.random.default_rng(seed).standard_normal((size, size)),
                        sigma=length_um, mode="wrap")
    return np.round(255 * (u - u.min()) / (u.max() - u.min()))


def load(folder, name):
    with np.load(Path(folder) / f"{name}.npz") as f:
        return {k: f[k] for k in f.files}


def end(p):
    return np.concatenate([p["v_end"], p["c_end"], p["g_end"]])


def runs(folder):
    """The 78 runs: name -> (saved phases in order, how it starts)."""
    out = {}
    for length in (25, 100):
        for seed in range(1, 13):
            n = f"basin2_L{length}_r{seed:02d}"
            phases = [f"init_{n}"] + ([f"sim_{n}"] if (Path(folder) / f"sim_{n}.npz").exists() else [])
            out[n] = (phases, ("image", length, seed))
    for k in SOURCES:
        for label, _, _ in DISTURBANCES:
            n = f"pert2_{k}_{label}"
            phases = [f"sim_{n}"] + ([f"sim_cont_{n}"] if (Path(folder) / f"sim_cont_{n}.npz").exists() else [])
            out[n] = (phases, ("state", f"init_{n}"))
    return out


def first_state(t, folder, start):
    if start[0] == "image":
        return solver.begin(t, solver.anion_from_image(t, random_red(*start[1:])))
    p = load(folder, start[1])
    return solver.begin(t, p["c_end"], p["g_end"])


def worst(t, a, b):
    return float(np.abs(a[:t.n] - b[:t.n]).max() * MV)


def one_run(folder, name, phases, start):
    """Checks d, f and g for one settled run."""
    t, exact = solver.Tissue(), solver.Tissue(lead=0.01)
    last = end(load(folder, phases[-1]))
    r = dict(run=name)
    root, root_exact = (solver.newton(x, last[t.n:2 * t.n]) for x in (t, exact))
    r["newton_moves_mV"] = None if root is None else worst(t, root, last)
    r["newton_moves_exact_mV"] = None if root_exact is None else worst(t, root_exact, last)
    y = first_state(t, folder, start)
    if start[0] == "image":
        sample = load(folder, phases[0])["v"][0]
        steps = 3000 + 1        # the first sample is taken after step 3001
        r["first_sample_mV"] = float(np.abs(solver.march(t, y, steps)[:t.n] - sample).max() * MV)
    for _ in phases[1:]:        # BETSE resets the voltage where the run was extended
        y = solver.integrate(t, y, 6000.0)
        y = solver.begin(t, *solver.split(t, y)[1:])
    state, slowest, seconds = solver.settle(t, y)
    r["integrator_vs_betse_mV"] = None if state is None else worst(t, state, last)
    r["seconds"] = seconds + 6000.0 * (len(phases) - 1)
    return r, None if root is None else root.tolist()


def path(folder, phase):
    """Check e: the port from the first sample on, against every later one."""
    t = solver.Tissue()
    p = load(folder, phase)
    y = np.concatenate([p["v"][0], p["c"][0], p["g"][0]])
    off = []
    for k in range(1, len(p["v"])):
        y = solver.march(t, y, 3000)
        off.append(np.abs(y[:t.n] - p["v"][k]).max() * MV)
    return dict(phase=phase, samples=len(off), worst_mV=float(max(off)), last_mV=float(off[-1]))


def approach(folder, names, state):
    """Check h: rate of BETSE's final approach to a pattern, from the run that shows
    it best, against the slowest eigenvalue. Window: 1e-2 to 1e-6 mV from the state."""
    t = solver.Tissue(lead=0.01)
    state = solver.newton(t, np.asarray(state)[t.n:2 * t.n])
    best = None
    for n in names:
        p = load(folder, n)
        d = np.abs(p["v"] - state[:t.n]).max(axis=1) * MV
        k = np.flatnonzero((d < 1e-2) & (d > 1e-6))
        if len(k) >= 5 and (best is None or len(k) > len(best[1])):
            best = (n, k, d, p["time"])
    w = solver.eigenvalues(t, state)
    r = dict(slowest_eigenvalue=float(w[0].real), imaginary=float(abs(w[0].imag)),
             time_constant_s=float(-1 / w[0].real))
    if best is not None:
        n, k, d, time = best
        k = k[-20:]
        r.update(phase=n, samples=len(k), measured=float(np.polyfit(time[k], np.log(d[k]), 1)[0]))
        r["measured_over_eigenvalue"] = r["measured"] / r["slowest_eigenvalue"]
    return r


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("folder", type=Path)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--out", type=Path, default=HERE / "checks.json")
    a = ap.parse_args()
    t = solver.Tissue()
    everything = runs(a.folder)
    settled = {n: x for n, x in everything.items() if n != UNSETTLED}
    sources = [f"{p}_{n}" for _, n, p in SOURCES.values()] + [f"sim_{UNSETTLED}"]
    with ProcessPoolExecutor(a.jobs) as pool:
        paths = [pool.submit(path, a.folder, s) for s in sources]
        jobs = {n: pool.submit(one_run, a.folder, n, *x) for n, x in settled.items()}
        rows = {n: j.result() for n, j in jobs.items()}
        paths = [j.result() for j in paths]
        # Patterns: the root nearest each source run's end state.
        ref = {k: end(load(a.folder, f"{p}_{n}")) for k, (_, n, p) in SOURCES.items()}
        members = {k: [] for k in ref}
        table = []
        for n, (r, root) in rows.items():
            near = min(ref, key=lambda k: worst(t, ref[k], np.asarray(root))) if root else None
            r["pattern"] = near if near and worst(t, ref[near], np.asarray(root)) < SAME_MV else None
            if r["pattern"]:
                members[near].append((n, root))
            table.append(r)
        rates = {k: pool.submit(approach, a.folder, [settled[n][0][-1] for n, _ in m], m[0][1])
                 for k, m in members.items() if m}
        rates = {k: j.result() for k, j in rates.items()}

    newton = [r["newton_moves_mV"] for r in table]
    same = [r["integrator_vs_betse_mV"] is not None and r["integrator_vs_betse_mV"] < SAME_MV
            for r in table]
    ratio = {k: r.get("measured_over_eigenvalue") for k, r in rates.items()}
    shown = [x for x in ratio.values() if x is not None]
    starts = [r["first_sample_mV"] for r in table if "first_sample_mV" in r]
    summary = dict(
        runs=len(table),
        d=dict(worst_mV=None if None in newton else max(newton),
               worst_exact_mV=max(r["newton_moves_exact_mV"] for r in table),
               patterns={k: len(m) for k, m in members.items()},
               passed=None not in newton and max(newton) <= 0.1
               and sum(map(len, members.values())) == len(table) and all(members.values())),
        e=dict(worst_mV=max(p["worst_mV"] for p in paths),
               passed=all(p["worst_mV"] <= 0.01 for p in paths)),
        f=dict(starts=len(starts), worst_mV=max(starts), passed=max(starts) <= 0.01),
        g=dict(same=sum(same), different=[r["run"] for r, s in zip(table, same) if not s],
               passed=sum(same) >= 76),
        h=dict(ratio=ratio, passed=all(x >= 0.95 for x in shown)
               and sum(abs(x - 1) <= 0.05 for x in shown) >= 5))
    a.out.write_text(json.dumps(dict(summary=summary, rates=rates, paths=paths, runs=table),
                                indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
