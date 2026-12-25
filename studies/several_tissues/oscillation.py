"""An unplanned check: do the starts that never settle oscillate, and does BETSE show it?

Not part of the design in README.md. Added on 2026-12-25, after the runs showed
starts that reach no steady state within the 1,000,000 s the solver follows them.

usage (Python of the BETSE install, from the run directory, after
       `tissues.py make` and `tissues.py seed` for tissues 1, 3 and 5):
    oscillation.py make                       # six configs: two such starts on each of T1, T3, T5
    oscillation.py bundle <out.npz>           # after the runs: tissues and voltages, one file
usage (any Python):
    oscillation.py compare <bundle.npz> [--out oscillation_betse.json]
    oscillation.py classify <dir with T1.npz ...> [--out oscillation.json] [--jobs N] [--betse] [--only T4] [--part 1/4]
    oscillation.py join <oscillation.json> <record.json> [<record.json> ...]

`compare` follows each BETSE run with BETSE's own time steps in the solver, as
check a does, and measures the swing and period of BETSE's own voltages.
`classify` takes every start of the study that did not settle and measures
what the solver's path does after 40,000 s. With --betse it does so as well for
BETSE's form of the equations (its time step in the Anion flux, `lead` in
solver.py), and follows the start with BETSE's own time steps for the 30,000 s
of the BETSE runs; and both again from where the solver's path ended, which is
on the cycle if there is one. in_job_oscillation.sh runs the BETSE part as a
cloud job, cloud_classify.sh runs `classify --betse` as one.
"""
import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parent / "direct_steady_states")]

TISSUES = ("T1", "T2", "T3", "T4", "T5")
# Starts that did not settle in the study's runs: (tissue, length of the image in um, seed).
RUNS = {"T1_L25_r1185": ("T1", 25, 1185), "T1_L100_r2606": ("T1", 100, 2606),
        "T3_L25_r1049": ("T3", 25, 1049), "T3_L100_r2008": ("T3", 100, 2008),
        "T5_L25_r1442": ("T5", 25, 1442), "T5_L100_r2325": ("T5", 100, 2325)}
RUN_S, SAMPLE_S, KEEP = 30000.0, 30.0, 3        # BETSE samples every 30 s; every third is carried home
LIMIT_MV = 0.01                                 # the port against BETSE, as in check a
SWING_MV, STEADY = 1.0, 0.9                     # oscillating: more than 1 mV, and not shrinking
SAME_CONSTANT = 1e-12                           # relative
LEAD_S, WATCH_S, EVERY_S = 40000.0, 12000.0, 25.0      # classify
STILL_MV, SAME_MV = 0.01, 1.0                   # stepped: at rest, and at one of the tissue's patterns


def cycle(time, v):
    """Swing and period of voltages v (samples by cells, mV) over the second half of `time`."""
    late = np.flatnonzero(time > time[0] + (time[-1] - time[0]) / 2)
    third, last = late[:len(late) // 2], late[len(late) // 2:]
    swing_third, swing_last = np.ptp(v[third], axis=0), np.ptp(v[last], axis=0)
    cell = int(swing_last.argmax())
    x, when = v[late, cell] - v[late, cell].mean(), time[late]
    k = np.flatnonzero((x[:-1] < 0) & (x[1:] >= 0))
    up = when[k] + (when[k + 1] - when[k]) * (-x[k]) / (x[k + 1] - x[k])        # where it crosses its mean, rising
    ratio = float(swing_last.max() / swing_third.max()) if swing_third.max() > 0 else float("nan")
    return dict(swing_mV=float(swing_last.max()), swing_before_mV=float(swing_third.max()), swing_ratio=ratio,
                cells_over_1mV=int((swing_last > SWING_MV).sum()), cell=cell,
                period_s=float(np.diff(up).mean()) if len(up) > 2 else None,
                oscillates=bool(swing_last.max() > SWING_MV and ratio >= STEADY))


def make(a):
    from basins.make_configs import random_bitmap
    from grn_common import grn_config, yaml

    for label, (tissue, length, seed) in RUNS.items():
        bitmap = f"geo/random_L{length}_r{seed}.png"
        random_bitmap(length, seed, Path(bitmap))
        name = f"osc_{label}"
        config = grn_config(name, asym="gradient_bitmap", bitmap=bitmap, world=f"world_{tissue}.betse.gz",
                            init_total=RUN_S, sim_total=60.0, sample=SAMPLE_S, here=Path("."))
        with open(f"{name}.yaml", "w", encoding="utf-8") as f:
            yaml.dump(config, f)
    print(f"{len(RUNS)} configs")


def bundle(a):
    from export_paths import export as export_path
    from export_tissue import main as export_tissue

    out = {}
    Path("paths").mkdir(exist_ok=True)
    for label in RUNS:
        state = Path("INITS") / f"init_osc_{label}.betse.gz"
        export_tissue(str(state), f"tissue_{label}.npz")
        export_path(state, Path("paths"))
        with np.load(f"tissue_{label}.npz") as f:
            out.update({f"{label}__tissue__{name}": f[name] for name in f.files})
        with np.load(Path("paths") / f"init_osc_{label}.npz") as f:
            # float32 keeps a voltage to 4e-6 mV, far inside the 0.01 mV of the comparison
            out.update({f"{label}__v": f["v"][::KEEP].astype(np.float32), f"{label}__time": f["time"][::KEEP],
                        f"{label}__samples": np.array(len(f["v"]))})
    np.savez_compressed(a.out, **out)


def compare_one(bundle, label):
    import solver
    from checks import random_red

    tissue, length, seed = RUNS[label]
    committed_file = HERE / "tissues" / f"{tissue}.npz"
    t = solver.Tissue(committed_file)
    with np.load(bundle) as f:
        head = f"{label}__tissue__"
        betse = {name[len(head):]: f[name] for name in f.files if name.startswith(head)}
        v, time, samples = f[f"{label}__v"].astype(float), f[f"{label}__time"], int(f[f"{label}__samples"])
    with np.load(committed_file) as f:
        committed = {name: f[name] for name in f.files}
    # BETSE must have had the tissue the study used: the same world, seeded again.
    differs = sorted(name for name in committed
                     if not (name in betse and committed[name].shape == betse[name].shape
                             and np.allclose(committed[name], betse[name], rtol=SAME_CONSTANT, atol=0)))
    start = solver.begin(t, solver.anion_from_image(t, random_red(length, seed)))
    every = int(round(SAMPLE_S / t.dt))
    # One march taken in parts: on a path that does not settle, a part begun afresh would not die away.
    y, dv = solver.march(t, start, every + 1, carry=True)       # the first sample follows step 3001
    off = [np.abs(y[:t.n] - v[0]).max() * 1e3]
    for s in range(1, len(v)):
        y, dv = solver.march(t, y, every * KEEP, dv=dv, carry=True)
        off.append(np.abs(y[:t.n] - v[s]).max() * 1e3)
    smooth = solver.integrate(t, start, float(time[-1]), t_eval=np.asarray(time, dtype=float))[:, :t.n] * 1e3
    return dict(
        tissue=tissue, length=length, seed=seed, samples_in_betse=samples, samples_compared=len(v),
        seconds=float(time[-1]), tissue_arrays_that_differ=differs,
        port_first_sample_mV=float(off[0]), port_worst_mV=float(max(off)),
        port_follows_betse=bool(max(off) <= LIMIT_MV and not differs),
        betse=cycle(np.asarray(time, dtype=float), v * 1e3),
        solver_continuous=cycle(np.asarray(time, dtype=float), smooth))


def compare(a):
    from concurrent.futures import ProcessPoolExecutor

    with ProcessPoolExecutor(min(len(RUNS), a.jobs)) as pool:
        rows = list(pool.map(compare_one, [a.bundle] * len(RUNS), RUNS))
    record = dict(zip(RUNS, rows))
    record["port_follows_betse_in_all"] = all(r["port_follows_betse"] for r in rows)
    record["betse_oscillates_in"] = sum(r["betse"]["oscillates"] for r in rows)
    record["runs"] = len(rows)
    if a.out:
        a.out.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(record, indent=1))


def watched(t, y):
    """The state the solver's path from y ends in, and its `cycle` after LEAD_S."""
    import solver

    y = solver.integrate(t, y, LEAD_S)
    time = np.arange(EVERY_S, 2 * WATCH_S + 1e-9, EVERY_S)     # `cycle` reads the second half
    path = solver.integrate(t, y, 2 * WATCH_S, t_eval=time)
    return path[-1], cycle(time, path[:, :t.n] * 1e3)


def stepped_path(t, y):
    """Voltages (mV) and times along BETSE's own steps from y, at the samples a BETSE run carries home."""
    import solver

    every = int(round(SAMPLE_S / t.dt))
    samples = int(round(RUN_S / SAMPLE_S)) // KEEP
    y, dv = solver.march(t, y, every + 1, carry=True)           # BETSE's first sample follows step 3001
    v = [y[:t.n] * 1e3]
    for _ in range(samples - 1):
        y, dv = solver.march(t, y, every * KEEP, dv=dv, carry=True)
        v.append(y[:t.n] * 1e3)
    return t.dt * (every + 1 + every * KEEP * np.arange(samples)), np.array(v)


def at_rest(time, v, patterns, names):
    """Whether the last quarter of a path is still, and the tissue's pattern nearest to its end."""
    last = time > time[0] + 0.75 * (time[-1] - time[0])
    swing = float(np.ptp(v[last], axis=0).max())
    gap = np.abs(patterns - v[-1]).max(axis=1)
    k = int(gap.argmin())
    return dict(last_quarter_swing_mV=swing, still=bool(swing <= STILL_MV), nearest_pattern=str(names[k]),
                nearest_worst_cell_mV=float(gap[k]), at_a_pattern=bool(swing <= STILL_MV and gap[k] < SAME_MV))


def stepped(t, y, patterns, names):
    time, v = stepped_path(t, y)
    return dict(followed_s=float(time[-1]), **cycle(time, v), **at_rest(time, v, patterns, names))


def classify_one(tissue_file, tissue, length, seed, results_file=None):
    """What one start does in the solver; given the tissue's results, also in BETSE's form and by its steps."""
    import solver
    from checks import random_red

    t = solver.Tissue(tissue_file)
    start = solver.begin(t, solver.anion_from_image(t, random_red(length, seed)))
    end, found = watched(t, start)
    row = dict(tissue=tissue, length=length, seed=seed, **found)
    if results_file is not None:
        with np.load(results_file) as f:
            patterns, names = f["pattern_v"], f["pattern_names"]
        form = solver.Tissue(tissue_file, lead=t.dt)        # BETSE's time step in the Anion flux
        row["betse_form"] = watched(form, start)[1]
        row["betse_form_from_the_end"] = watched(form, end)[1]
        row["betse_steps"] = stepped(t, start, patterns, names)
        row["betse_steps_from_the_end"] = stepped(t, end, patterns, names)
    return row


def summarise(rows, starts, betse):
    """The record of `classify`: every start's row, and each tissue's counts. starts: {tissue: starts it had}."""
    record = dict(followed_s=LEAD_S + 2 * WATCH_S, watched_s=WATCH_S, sampled_every_s=EVERY_S, tissues={}, starts=rows)
    for k, total in starts.items():
        mine = [r for r in rows if r["tissue"] == k]
        swings, periods = [r["swing_mV"] for r in mine], [r["period_s"] for r in mine if r["period_s"]]
        record["tissues"][k] = dict(
            starts=total, not_settled=len(mine), oscillating=sum(r["oscillates"] for r in mine),
            swing_mV=[min(swings), max(swings)] if mine else None,
            period_s=[min(periods), max(periods)] if periods else None,
            by_length={str(L): sum(r["length"] == L for r in mine) for L in (25, 100)})
        if betse:
            steps = [r["betse_steps"] for r in mine]
            record["tissues"][k]["betse"] = dict(
                steps_oscillating=sum(r["oscillates"] for r in steps),
                steps_at_rest_at_a_pattern=sum(r["at_a_pattern"] and not r["oscillates"] for r in steps),
                steps_neither=sum(not r["at_a_pattern"] and not r["oscillates"] for r in steps),
                patterns_reached=sorted({r["nearest_pattern"] for r in steps if r["at_a_pattern"] and not r["oscillates"]}),
                steps_from_the_end_oscillating=sum(r["betse_steps_from_the_end"]["oscillates"] for r in mine),
                form_oscillating=sum(r["betse_form"]["oscillates"] for r in mine),
                form_from_the_end_oscillating=sum(r["betse_form_from_the_end"]["oscillates"] for r in mine),
                form_agrees_with_steps=sum(r["betse_form"]["oscillates"] == r["betse_steps"]["oscillates"] for r in mine))
    return record


def classify(a):
    from concurrent.futures import ProcessPoolExecutor

    part, parts = (int(x) for x in a.part.split("/"))
    plan, starts = [], {}
    for k in ([a.only] if a.only else TISSUES):
        if not (a.folder / f"{k}.npz").exists():
            continue
        with np.load(a.folder / f"{k}.npz") as f:
            unsettled = np.isnan(f["start_slowest"]) & ~f["start_failed"]
            starts[k] = int(len(unsettled))
            plan += [(HERE / "tissues" / f"{k}.npz", k, int(length), int(seed), a.folder / f"{k}.npz" if a.betse else None)
                     for length, seed in zip(f["start_length"][unsettled], f["start_seed"][unsettled])]
    plan = plan[part - 1::parts]                # every `parts`-th start, so that the parts take about as long
    with ProcessPoolExecutor(a.jobs) as pool:
        rows = list(pool.map(classify_one, *zip(*plan))) if plan else []
    record = summarise(rows, starts, a.betse)
    if a.out:
        a.out.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(record["tissues"], indent=1))


def join(a):
    """One record from several: the parts of a tissue run as separate jobs, and tissues run at different times."""
    records = [json.loads(p.read_text(encoding="utf-8")) for p in a.records]
    rows = [r for x in records for r in x["starts"]]
    keys = [(r["tissue"], r["length"], r["seed"]) for r in rows]
    if len(keys) != len(set(keys)):
        raise SystemExit("a start is in more than one record")
    starts = {}
    for x in records:
        for k, t in x["tissues"].items():
            if starts.setdefault(k, t["starts"]) != t["starts"]:
                raise SystemExit(f"the records disagree on the starts of {k}")
    rows.sort(key=lambda r: (r["tissue"], r["length"], r["seed"]))
    record = summarise(rows, {k: starts[k] for k in TISSUES if k in starts}, all("betse_steps" in r for r in rows))
    a.out.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(record["tissues"], indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(required=True)
    sub.add_parser("make").set_defaults(do=make)
    b = sub.add_parser("bundle")
    b.add_argument("out", type=Path)
    b.set_defaults(do=bundle)
    c = sub.add_parser("compare")
    c.add_argument("bundle", type=Path)
    c.add_argument("--out", type=Path)
    c.add_argument("--jobs", type=int, default=3)
    c.set_defaults(do=compare)
    d = sub.add_parser("classify")
    d.add_argument("folder", type=Path)
    d.add_argument("--out", type=Path)
    d.add_argument("--jobs", type=int, default=4)
    d.add_argument("--betse", action="store_true", help="also BETSE's form of the equations, and its own steps")
    d.add_argument("--only", choices=TISSUES, help="one tissue instead of all whose results are in the folder")
    d.add_argument("--part", default="1/1", help="k/n: the k-th of n parts of the starts, for several jobs")
    d.set_defaults(do=classify)
    j = sub.add_parser("join")
    j.add_argument("out", type=Path)
    j.add_argument("records", type=Path, nargs="+")
    j.set_defaults(do=join)
    a = ap.parse_args()
    a.do(a)


if __name__ == "__main__":
    main()
