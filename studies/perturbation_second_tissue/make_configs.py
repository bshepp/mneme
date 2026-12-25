"""Generate the runs of the second-tissue perturbation study.

usage: make_configs.py --basins <dir> --september <dir> [--trial] [--jobs 3]
       make_configs.py extend <run> [<run> ...]

Writes, in the current directory, one changed saved state
(INITS/init_<run>.betse.gz) and one config per run, pert2_<pattern>_<label>,
the run list pert2_runs.txt, and perturbations.json with the size of every
change. The runs are those of design.py. --basins and --september are the
run directories of studies/basins_second_tissue and of studies/multistability's
gene-network runs, which hold the saved end states of the nine patterns.

--trial writes two 600 s runs instead (trial_runs.txt), which are not part of
the study. `extend` copies the end state of finished runs to
cont_<run> for one further EXTEND_S (extend_runs.txt).

Run with the Python of the BETSE install, from a directory holding
paper_grn.yaml, geo/, extra_configs/ and INITS/world_full_grn.betse.gz.
Then: make_queue.py <run_dir> --phase sim --list pert2_runs.txt
(in studies/basins_second_tissue), and studies/run_queue.sh.
"""
import argparse
import json
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from grn_common import grn_config, yaml
from perturbation_second_tissue.design import DISTURBANCES, SOURCES, depolarised, disturb

HERE = Path(".")
WORLD = "world_full_grn.betse.gz"        # the 246-cell world of studies/multistability
SIM_S, EXTEND_S, TRIAL_S, SAMPLE_S = 6000.0, 6000.0, 600.0, 30.0

# One state saved after a sim phase, unchanged; one saved after an init, changed.
TRIAL = {"B": ["ctrl"], "A": ["noise_s1p0_r1"]}


def write_run(name, total):
    # Every run gets the same parameters. The Anion's initial distribution in
    # the config acts only in an init phase, and these runs have none.
    c = grn_config(name, asym="gradient_bitmap", world=WORLD, init_total=SIM_S,
                   sim_total=total, sample=SAMPLE_S, here=HERE)
    with open(HERE / f"{name}.yaml", "w", encoding="utf-8") as f:
        yaml.dump(c, f)


def write_list(filename, names):
    (HERE / filename).write_text("\n".join(names) + "\n", encoding="utf-8", newline="\n")


def make_pattern(pattern, source, labels, prefix, total):
    """Write one pattern's changed states and configs; return the record."""
    from betse.science import filehandling as fh

    sim, cells, p = fh.loadSim(str(source))
    molecule = sim.grn.core.molecules["Anion"]
    c0 = np.array(molecule.c_cells)
    depol = depolarised(np.asarray(sim.vm_ave))
    record = dict(source=source.name, n_cells=len(c0), n_depolarised=int(depol.sum()),
                  anion_depolarised=float(c0[depol].mean()),
                  anion_polarised=float(c0[~depol].mean()), runs={})
    for label, kind, par in DISTURBANCES:
        if label not in labels:
            continue
        name = f"{prefix}_{pattern}_{label}"
        c = disturb(c0, depol, kind, par)
        # Only this array differs between a pattern's runs, and saving does
        # not change it, so one loaded copy serves them all.
        molecule.c_cells[:] = c
        fh.saveSim(str(HERE / "INITS" / f"init_{name}.betse.gz"), [sim, cells, p])
        write_run(name, total)
        rel = np.abs(c - c0) / c0
        record["runs"][name] = dict(kind=kind, parameter=par,
                                    anion_max_relative_change=float(rel.max()),
                                    anion_mean_relative_change=float(rel.mean()),
                                    n_cells_changed=int((rel > 1e-12).sum()))
    return record


def extend(runs):
    for n in runs:
        if n.startswith("cont_"):
            raise SystemExit(f"{n}: a run is extended once only (README.md)")
        if not (HERE / "SIMS" / f"sim_{n}.betse.gz").is_file():
            raise SystemExit(f"{n}: no saved end state to extend")
    for n in runs:
        shutil.copyfile(HERE / "SIMS" / f"sim_{n}.betse.gz",
                        HERE / "INITS" / f"init_cont_{n}.betse.gz")
        write_run(f"cont_{n}", EXTEND_S)
    write_list("extend_runs.txt", [f"cont_{n}" for n in runs])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("command", nargs="?", choices=["extend"])
    ap.add_argument("runs", nargs="*")
    ap.add_argument("--basins", type=Path)
    ap.add_argument("--september", type=Path)
    ap.add_argument("--trial", action="store_true")
    ap.add_argument("--jobs", type=int, default=3, help="patterns prepared at the same time")
    a = ap.parse_args(argv)
    if not (HERE / "INITS" / WORLD).is_file():
        raise SystemExit(f"INITS/{WORLD} not found: run from the run directory")
    if a.command == "extend":
        if not a.runs:
            raise SystemExit("extend needs at least one run name")
        extend(a.runs)
        return
    if a.basins is None or a.september is None:
        ap.error("--basins and --september are needed")

    prefix, total = ("trial", TRIAL_S) if a.trial else ("pert2", SIM_S)
    everything = [label for label, _, _ in DISTURBANCES]
    plan = TRIAL if a.trial else {k: everything for k in SOURCES}
    roots = {"basins": a.basins, "september": a.september}
    source = {k: roots[SOURCES[k][0]] / f"{SOURCES[k][2].upper()}S"
              / f"{SOURCES[k][2]}_{SOURCES[k][1]}.betse.gz" for k in plan}
    missing = [str(s) for s in source.values() if not s.is_file()]
    if missing:
        raise SystemExit("saved states not found:\n" + "\n".join(missing))
    names = [f"{prefix}_{k}_{label}" for k in plan for label in plan[k]]
    done = [n for n in names if (HERE / "RESULTS" / n).exists()]
    if done:
        raise SystemExit(f"{len(done)} runs already have results here, e.g. {done[0]}: "
                         "their starting states are not written again")
    with ProcessPoolExecutor(a.jobs) as pool:
        jobs = {k: pool.submit(make_pattern, k, source[k], plan[k], prefix, total) for k in plan}
        record = {k: j.result() for k, j in jobs.items()}
    (HERE / ("trial.json" if a.trial else "perturbations.json")).write_text(
        json.dumps(record, indent=1) + "\n", encoding="utf-8", newline="\n")
    write_list("trial_runs.txt" if a.trial else "pert2_runs.txt", names)
    print(f"{len(names)} runs written")


if __name__ == "__main__":
    main()
