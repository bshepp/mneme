"""Make the five tissues with BETSE, export them, and check the solver on each.

usage (Python of the BETSE install, from the run directory):
    tissues.py make                                   # configs and the starting image
    tissues.py seed <1 to 5>                          # BETSE seeds that tissue's world
    tissues.py export <dir for T1.npz ...> <dir for the runs' paths>     # after the runs
    tissues.py bundle <dir of tissues> <dir of paths> <out.npz>          # one file to carry home
usage (any Python):
    tissues.py unbundle <bundle.npz> <dir for tissues> <dir for paths>
    tissues.py compare <dir of tissues> <dir of paths> [--out check_a.json]

`make` writes one config per tissue, tissue_T1 to tissue_T5, each with its own
world file. `seed` sets numpy's random generator to the tissue's number and
has BETSE seed the world, so that the same world can be made again. BETSE
then runs 6,000 s on each from the same random start (`betse init`; README.md,
check a). `compare` follows each of those runs with BETSE's own time steps in
the solver. in_job.sh does the BETSE part as a cloud job.

The run directory holds paper_grn.yaml, geo/ and extra_configs/, as for the
other gene-network studies (studies/betse_configs/README.md).
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parent / "direct_steady_states")]

TISSUES = ("T1", "T2", "T3", "T4", "T5")
LENGTH_UM, SEED = 100, 1                # the check run's starting image
RUN_S, SAMPLE_S = 6000.0, 30.0
LIMIT_MV = 0.01


def make(a):
    from basins.make_configs import random_bitmap
    from grn_common import grn_config, yaml

    bitmap = f"geo/random_L{LENGTH_UM}_r{SEED}.png"
    random_bitmap(LENGTH_UM, SEED, Path(bitmap))
    for k in TISSUES:
        name = f"tissue_{k}"
        config = grn_config(name, asym="gradient_bitmap", bitmap=bitmap, world=f"world_{k}.betse.gz",
                            init_total=RUN_S, sim_total=60.0, sample=SAMPLE_S, here=Path("."))
        with open(f"{name}.yaml", "w", encoding="utf-8") as f:
            yaml.dump(config, f)
    print(f"{len(TISSUES)} configs")


def seed(a):
    from betse.__main__ import main as betse
    from betse.science import filehandling as fh

    k = TISSUES[a.number - 1]
    np.random.seed(a.number)            # BETSE places the cells with numpy's global generator
    code = betse(["--headless", "--log-file", str(Path("logs") / f"seed_{k}.betse.log"), "seed", f"tissue_{k}.yaml"])
    if code:
        raise SystemExit(code)
    cells, _ = fh.loadWorld(str(Path("INITS") / f"world_{k}.betse.gz"))
    centres = np.round(np.asarray(cells.cell_centres), 12)
    print(f"{k}: {len(centres)} cells, placement {hashlib.sha256(centres.tobytes()).hexdigest()[:16]}", flush=True)


def export(a):
    from export_paths import export as export_path
    from export_tissue import main as export_tissue

    a.tissues.mkdir(parents=True, exist_ok=True)
    a.paths.mkdir(parents=True, exist_ok=True)
    for k in TISSUES:
        state = Path("INITS") / f"init_tissue_{k}.betse.gz"
        export_tissue(str(state), str(a.tissues / f"{k}.npz"))
        export_path(state, a.paths)


def bundle(a):
    """Everything check a and the study need, in one file: the tissues, and each run's voltages."""
    out = {}
    for k in TISSUES:
        with np.load(a.tissues / f"{k}.npz") as f:
            out.update({f"{k}__tissue__{name}": f[name] for name in f.files})
        with np.load(a.paths / f"init_tissue_{k}.npz") as f:
            # float32 keeps a voltage to 4e-6 mV, far inside the 0.01 mV of check a
            out.update({f"{k}__path__v": f["v"].astype(np.float32), f"{k}__path__time": f["time"],
                        f"{k}__path__c_first": f["c"][0], f"{k}__path__c_last": f["c"][-1]})
    np.savez_compressed(a.out, **out)


def unbundle(a):
    a.tissues.mkdir(parents=True, exist_ok=True)
    a.paths.mkdir(parents=True, exist_ok=True)
    with np.load(a.bundle) as f:
        for k in TISSUES:
            for part, target in (("tissue", a.tissues / f"{k}.npz"), ("path", a.paths / f"init_tissue_{k}.npz")):
                head = f"{k}__{part}__"
                np.savez_compressed(target, **{name[len(head):]: f[name] for name in f.files
                                               if name.startswith(head)})
    print(f"{len(TISSUES)} tissues in {a.tissues}, their runs in {a.paths}")


def compare_one(tissues, paths, k):
    import solver
    from checks import random_red

    t = solver.Tissue(tissues / f"{k}.npz")
    with np.load(paths / f"init_tissue_{k}.npz") as f:
        v, c_first, c_last = f["v"].astype(float), f["c_first"], f["c_last"]
    y = solver.begin(t, solver.anion_from_image(t, random_red(LENGTH_UM, SEED)))
    y = solver.march(t, y, 3001)                        # the first sample follows step 3001
    off, anion_first = [np.abs(y[:t.n] - v[0]).max() * 1e3], np.abs(y[t.n:2 * t.n] - c_first).max()
    for s in range(1, len(v)):
        y = solver.march(t, y, 3000)
        off.append(np.abs(y[:t.n] - v[s]).max() * 1e3)
    return dict(
        cells=int(t.n), junctions=int(t.m), samples=len(v), first_sample_mV=float(off[0]),
        worst_mV=float(max(off)), anion_first_sample=float(anion_first),
        anion_last_sample=float(np.abs(y[t.n:2 * t.n] - c_last).max()),
        start_uniform_voltage=bool(np.ptp(t.v_start) == 0.0),
        voltage_range_at_end_mV=float(np.ptp(v[-1]) * 1e3),
        moved_in_last_sample_mV=float(np.abs(v[-1] - v[-2]).max() * 1e3),
        passed=bool(len(v) == 199 and max(off) <= LIMIT_MV))


def compare(a):
    from concurrent.futures import ProcessPoolExecutor

    with ProcessPoolExecutor(len(TISSUES)) as pool:
        rows = list(pool.map(compare_one, [a.tissues] * len(TISSUES), [a.paths] * len(TISSUES), TISSUES))
    record = dict(zip(TISSUES, rows))
    record["passed"] = all(r["passed"] for r in rows)
    if a.out:
        a.out.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(record, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(required=True)
    sub.add_parser("make").set_defaults(do=make)
    s = sub.add_parser("seed")
    s.add_argument("number", type=int, choices=range(1, len(TISSUES) + 1))
    s.set_defaults(do=seed)
    b = sub.add_parser("bundle")
    b.add_argument("tissues", type=Path)
    b.add_argument("paths", type=Path)
    b.add_argument("out", type=Path)
    b.set_defaults(do=bundle)
    u = sub.add_parser("unbundle")
    u.add_argument("bundle", type=Path)
    u.add_argument("tissues", type=Path)
    u.add_argument("paths", type=Path)
    u.set_defaults(do=unbundle)
    e = sub.add_parser("export")
    e.add_argument("tissues", type=Path)
    e.add_argument("paths", type=Path)
    e.set_defaults(do=export)
    c = sub.add_parser("compare")
    c.add_argument("tissues", type=Path)
    c.add_argument("paths", type=Path)
    c.add_argument("--out", type=Path)
    c.set_defaults(do=compare)
    a = ap.parse_args()
    a.do(a)


if __name__ == "__main__":
    main()
