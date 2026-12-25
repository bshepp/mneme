"""Copy the paths of the saved BETSE runs that step 1 compares against.

usage: <python of the BETSE environment> export_paths.py <betse-results dir> <out dir> [--jobs N]

Writes one .npz per saved phase with, at every sample, the voltage and Anion
of each cell and the opening of each junction, and the state at the end of
the phase. Runs already written are skipped.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

BASINS, PERTURB = "basins_second_tissue_2026-12", "perturbation_second_tissue_2026-12"
SEPTEMBER = "multistability_grn"


def sources(root):
    found = sorted((root / BASINS / "INITS").glob("init_basin2_*.betse.gz"))
    found += sorted((root / BASINS / "SIMS").glob("sim_basin2_*.betse.gz"))
    found += sorted((root / PERTURB / "INITS").glob("init_pert2_*.betse.gz"))
    found += sorted((root / PERTURB / "SIMS").glob("sim_*pert2_*.betse.gz"))
    found += [root / SEPTEMBER / f"{d}S" / f"{d.lower()}_perturb_grn_ic_near_uniform_1pct.betse.gz"
              for d in ("INIT", "SIM")]
    return found


def export(path, out):
    target = out / (path.name.replace(".betse.gz", "") + ".npz")
    if target.exists():
        return
    from betse.lib.pickle import pickles
    sim, cells, _ = pickles.load(str(path))
    anion = sim.grn.core.molecules["Anion"]
    first = np.asarray(cells.mem_i) < np.asarray(cells.nn_i)
    record = dict(v_end=sim.vm_ave, c_end=anion.c_cells, g_end=np.asarray(sim.gjopen)[first],
                  dv_end=np.asarray(sim.vgj)[first])
    # An INITS file of the perturbation study is a changed end state; its path is another run's.
    if not (path.parent.name == "INITS" and "pert2" in path.name):
        record.update(time=sim.time, v=sim.vm_ave_time, c=anion.c_cells_time,
                      g=np.asarray(sim.gjopen_time)[:, first])
    partial = target.with_suffix(".part.npz")
    np.savez(partial, **{k: np.asarray(x, dtype=float) for k, x in record.items()})
    partial.replace(target)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("root", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--jobs", type=int, default=3)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    found = sources(a.root)
    with ProcessPoolExecutor(a.jobs) as pool:
        for job in [pool.submit(export, f, a.out) for f in found]:
            job.result()
    print(f"{len(found)} phases in {a.out}")


if __name__ == "__main__":
    main()
