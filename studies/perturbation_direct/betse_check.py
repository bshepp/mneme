"""Check b of README.md: three BETSE runs of kinds of state BETSE had not been compared on.

usage (Python of the BETSE install, from the run directory):
    betse_check.py make <saved BETSE state of pattern A>
    betse_check.py export <out dir> <the same saved state>      # after the runs
usage (any Python):
    betse_check.py compare <dir written by export> [--out check_b.json]

`make` writes one changed state and one config per run (chk_A_<label>) and
chk_runs.txt, the way studies/perturbation_second_tissue did. `compare`
follows each run with BETSE's own time steps in the solver, started exactly
as BETSE starts from the edited state, and again with the change taking
effect at once (the form that failed on 2026-12-25; see README.md).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parent / "direct_steady_states")]
from design import depolarised, disturbed  # noqa: E402

CHECKS = ("erase_pol", "noise_s2p0_r1", "erase_depol_scatter_r1")
WORLD = "world_full_grn.betse.gz"
SIM_S, SAMPLE_S = 6000.0, 30.0
LIMIT_MV = 0.01


def make(a):
    from betse.science import filehandling as fh
    from grn_common import grn_config, yaml

    sim, cells, p = fh.loadSim(str(a.state))
    molecule = sim.grn.core.molecules["Anion"]
    c0, g0 = np.array(molecule.c_cells), np.array(sim.gjopen)
    depol = depolarised(np.asarray(sim.vm_ave))
    for label in CHECKS:
        name = f"chk_A_{label}"
        c, opened = disturbed(c0, depol, label)
        molecule.c_cells[:] = c
        sim.gjopen = np.ones_like(g0) if opened else g0.copy()
        fh.saveSim(str(Path("INITS") / f"init_{name}.betse.gz"), [sim, cells, p])
        config = grn_config(name, asym="gradient_bitmap", world=WORLD, init_total=SIM_S,
                            sim_total=SIM_S, sample=SAMPLE_S, here=Path("."))
        with open(f"{name}.yaml", "w", encoding="utf-8") as f:
            yaml.dump(config, f)
        print(f"{name}: Anion {c.min():.3f} to {c.max():.3f}, junctions {'opened' if opened else 'kept'}")
    Path("chk_runs.txt").write_text("".join(f"chk_A_{x}\n" for x in CHECKS), encoding="utf-8", newline="\n")


def export(a):
    from export_paths import export as export_one

    a.out.mkdir(parents=True, exist_ok=True)
    for label in CHECKS:
        for folder, phase in (("INITS", "init"), ("SIMS", "sim")):
            export_one(Path(folder) / f"{phase}_chk_A_{label}.betse.gz", a.out)
    export_one(a.state, a.out)
    (a.out / "source.txt").write_text(a.state.name.replace(".betse.gz", ""), encoding="utf-8")


def follow(t, start, v, c, **carried):
    """Largest difference from BETSE at each sample, in mV and in mmol/L."""
    y = solver_module().march(t, start, 3001, **carried)       # the first sample follows step 3001
    off_v, off_c = [np.abs(y[:t.n] - v[0]).max() * 1e3], [np.abs(y[t.n:2 * t.n] - c[0]).max()]
    for k in range(1, len(v)):
        y = solver_module().march(t, y, 3000)
        off_v.append(np.abs(y[:t.n] - v[k]).max() * 1e3)
        off_c.append(np.abs(y[t.n:2 * t.n] - c[k]).max())
    return dict(first_sample_mV=float(off_v[0]), worst_mV=float(max(off_v)), last_sample_mV=float(off_v[-1]),
                worst_anion=float(max(off_c)))


def solver_module():
    import solver
    return solver


def compare(a):
    solver = solver_module()
    t = solver.Tissue()
    source = (a.folder / "source.txt").read_text(encoding="utf-8").strip()
    with np.load(a.folder / f"{source}.npz") as f:
        before = f["c_end"]             # the Anion before the edit
    record = {}
    for label in CHECKS:
        with np.load(a.folder / f"init_chk_A_{label}.npz") as f:
            start = solver.begin(t, f["c_end"], f["g_end"])
            dv = f["dv_end"]
        with np.load(a.folder / f"sim_chk_A_{label}.npz") as f:
            v, c = f["v"], f["c"]
        as_betse = follow(t, start, v, c, dv=dv, seen=before)
        record[label] = dict(
            samples=len(v), **as_betse, passed=bool(as_betse["worst_mV"] <= LIMIT_MV),
            change_at_once=follow(t, start, v, c, dv=dv),
            anion_at_start=[float(start[t.n:2 * t.n].min()), float(start[t.n:2 * t.n].max())],
            moved_over_run_mV=float(np.abs(v[-1] - v[0]).max() * 1e3))
    record["passed"] = all(r["passed"] for r in record.values())
    if a.out:
        a.out.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(record, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(required=True)
    m = sub.add_parser("make")
    m.add_argument("state", type=Path)
    m.set_defaults(do=make)
    e = sub.add_parser("export")
    e.add_argument("out", type=Path)
    e.add_argument("state", type=Path)
    e.set_defaults(do=export)
    c = sub.add_parser("compare")
    c.add_argument("folder", type=Path)
    c.add_argument("--out", type=Path)
    c.set_defaults(do=compare)
    a = ap.parse_args()
    a.do(a)


if __name__ == "__main__":
    main()
