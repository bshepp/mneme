"""Check a of README.md: the solver away from the paper's couplings, against BETSE.

usage (Python of the BETSE install, from the run directory, after
       `several_tissues/tissues.py make` and `seed 1` there):
    betse_check.py make                       # three configs on tissue T1's world
    betse_check.py bundle <out.npz>           # after the runs: tissues and voltages, one file
usage (any Python):
    betse_check.py compare <bundle.npz> [--out check_a.json]

Three BETSE runs of 6,000 s on tissue T1, from the random start of the
several-tissues check: the Anion's gap-junction constant at 0.4 and at 3
times the paper's, and the gap junction surface area at a tenth. `compare`
gives the solver T1 as committed, with that one constant multiplied, and
follows each run with BETSE's own time steps. in_job.sh runs the BETSE part
as a cloud job.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parent / "direct_steady_states"), str(HERE.parent / "several_tissues")]

T1 = HERE.parent / "several_tissues" / "tissues" / "T1.npz"
PAPER_DGJ, PAPER_SURFACE = 5.0e-14, 1.0e-8
RUNS = {"D0.4": ("D", 0.4), "D3": ("D", 3.0), "G0.1": ("G", 0.1)}
LENGTH_UM, SEED = 100, 1
RUN_S, SAMPLE_S = 6000.0, 30.0
LIMIT_MV = 0.01
SAME_CONSTANT = 1e-12               # relative


def make(a):
    from grn_common import grn_config, yaml

    bitmap = f"geo/random_L{LENGTH_UM}_r{SEED}.png"
    if not Path(bitmap).exists():
        raise SystemExit(f"{bitmap} is missing: run several_tissues/tissues.py make first")
    for label, (kind, factor) in RUNS.items():
        name = f"sweep_{label}"
        change = dict(network={"Dgj": PAPER_DGJ * factor}) if kind == "D" else dict(gj_surface=PAPER_SURFACE * factor)
        config = grn_config(name, asym="gradient_bitmap", bitmap=bitmap, world="world_T1.betse.gz",
                            init_total=RUN_S, sim_total=60.0, sample=SAMPLE_S, here=Path("."), **change)
        with open(f"{name}.yaml", "w", encoding="utf-8") as f:
            yaml.dump(config, f)
    print(f"{len(RUNS)} configs")


def bundle(a):
    from export_paths import export as export_path
    from export_tissue import main as export_tissue

    out = {}
    Path("paths").mkdir(exist_ok=True)
    for label in RUNS:
        state = Path("INITS") / f"init_sweep_{label}.betse.gz"
        export_tissue(str(state), f"tissue_{label}.npz")
        export_path(state, Path("paths"))
        with np.load(f"tissue_{label}.npz") as f:
            out.update({f"{label}__tissue__{name}": f[name] for name in f.files})
        with np.load(Path("paths") / f"init_sweep_{label}.npz") as f:
            out.update({f"{label}__v": f["v"].astype(np.float32), f"{label}__c_last": f["c"][-1]})
    np.savez_compressed(a.out, **out)


def compare_one(bundle, label):
    import solver
    from checks import random_red

    kind, factor = RUNS[label]
    base = solver.Tissue(T1)
    t = solver.Tissue(T1, **(dict(D=base.D * factor) if kind == "D" else dict(G_gj=base.G_gj * factor)))
    with np.load(bundle) as f:
        head = f"{label}__tissue__"
        betse = {name[len(head):]: f[name] for name in f.files if name.startswith(head)}
        v, c_last = f[f"{label}__v"].astype(float), f[f"{label}__c_last"]
    with np.load(T1) as f:
        committed = {name: f[name] for name in f.files}
    # What BETSE had in that run against what the solver was given: only the one constant differs.
    changed = "D" if kind == "D" else "G_gj"
    differs = sorted(name for name in committed if name != changed
                     and not (committed[name].shape == betse[name].shape
                              and np.allclose(committed[name], betse[name], rtol=SAME_CONSTANT, atol=0)))
    given = t.D if kind == "D" else t.G_gj
    constant_off = float(np.abs(np.asarray(betse[changed]) / np.asarray(given) - 1).max())
    y = solver.begin(t, solver.anion_from_image(t, random_red(LENGTH_UM, SEED)))
    y = solver.march(t, y, 3001)
    off = [np.abs(y[:t.n] - v[0]).max() * 1e3]
    for s in range(1, len(v)):
        y = solver.march(t, y, 3000)
        off.append(np.abs(y[:t.n] - v[s]).max() * 1e3)
    return dict(
        kind=kind, factor=factor, samples=len(v), first_sample_mV=float(off[0]), worst_mV=float(max(off)),
        anion_last_sample=float(np.abs(y[t.n:2 * t.n] - c_last).max()),
        constant_relative_difference=constant_off, other_constants_that_differ=differs,
        voltage_range_at_end_mV=float(np.ptp(v[-1]) * 1e3),
        moved_in_last_sample_mV=float(np.abs(v[-1] - v[-2]).max() * 1e3),
        passed=bool(len(v) == 199 and max(off) <= LIMIT_MV and constant_off <= SAME_CONSTANT and not differs))


def compare(a):
    from concurrent.futures import ProcessPoolExecutor

    with ProcessPoolExecutor(len(RUNS)) as pool:
        rows = list(pool.map(compare_one, [a.bundle] * len(RUNS), RUNS))
    record = dict(zip(RUNS, rows))
    record["passed"] = all(r["passed"] for r in rows)
    if a.out:
        a.out.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(record, indent=1))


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
    c.set_defaults(do=compare)
    a = ap.parse_args()
    a.do(a)


if __name__ == "__main__":
    main()
