"""Make the five tissues with BETSE, export them, and check the solver on each.

usage (Python of the BETSE install, from the run directory):
    tissues.py make                                   # configs and the starting image
    tissues.py export <dir for T1.npz ...> <dir for the runs' paths>     # after the runs
usage (any Python):
    tissues.py compare <dir of tissues> <dir of paths> [--out check_a.json]

`make` writes one config per tissue, tissue_T1 to tissue_T5, each with its own
world file, and tissue_runs.txt. BETSE then seeds each world and runs 6,000 s
from the same random start (phases "seed,init"; see README.md, check a).
`compare` follows each of those runs with BETSE's own time steps in the solver.

The run directory holds paper_grn.yaml, geo/ and extra_configs/, as for the
other gene-network studies (studies/betse_configs/README.md).
"""
import argparse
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
    Path("tissue_runs.txt").write_text("".join(f"tissue_{k}\n" for k in TISSUES), encoding="utf-8",
                                       newline="\n")
    print(f"{len(TISSUES)} configs; queue each with phases seed,init")


def export(a):
    from export_paths import export as export_path
    from export_tissue import main as export_tissue

    a.tissues.mkdir(parents=True, exist_ok=True)
    a.paths.mkdir(parents=True, exist_ok=True)
    for k in TISSUES:
        state = Path("INITS") / f"init_tissue_{k}.betse.gz"
        export_tissue(str(state), str(a.tissues / f"{k}.npz"))
        export_path(state, a.paths)


def compare(a):
    import solver
    from checks import random_red

    record = {}
    for k in TISSUES:
        t = solver.Tissue(a.tissues / f"{k}.npz")
        with np.load(a.paths / f"init_tissue_{k}.npz") as f:
            v, c = f["v"], f["c"]
        y = solver.begin(t, solver.anion_from_image(t, random_red(LENGTH_UM, SEED)))
        y = solver.march(t, y, 3001)                    # the first sample follows step 3001
        off_v, off_c = [np.abs(y[:t.n] - v[0]).max() * 1e3], [np.abs(y[t.n:2 * t.n] - c[0]).max()]
        for s in range(1, len(v)):
            y = solver.march(t, y, 3000)
            off_v.append(np.abs(y[:t.n] - v[s]).max() * 1e3)
            off_c.append(np.abs(y[t.n:2 * t.n] - c[s]).max())
        record[k] = dict(
            cells=int(t.n), junctions=int(t.m), samples=len(v), first_sample_mV=float(off_v[0]),
            worst_mV=float(max(off_v)), worst_anion=float(max(off_c)),
            voltage_range_at_end_mV=float(np.ptp(v[-1]) * 1e3),
            moved_in_last_sample_mV=float(np.abs(v[-1] - v[-2]).max() * 1e3),
            passed=bool(len(v) == 199 and max(off_v) <= LIMIT_MV))
    record["passed"] = all(r["passed"] for r in record.values())
    if a.out:
        a.out.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(record, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(required=True)
    sub.add_parser("make").set_defaults(do=make)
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
