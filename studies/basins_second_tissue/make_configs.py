"""Generate BETSE configs for the second-tissue basin study.

usage: make_configs.py [--smoke]
       make_configs.py extend <run> [<run> ...]

Writes, in the current directory, one bitmap and one config per start:
basin2_L<len>_r<seed>.yaml, for two correlation lengths and twelve seeds, and
the run list basin2_runs.txt. The bitmaps come from studies/basins, so seeds
1 to 4 are the same images that study used, on a different tissue.

--smoke writes two short configs instead (smoke_runs.txt): the start of a
September run, to compare with its committed trace, and one start of this
study cut to 120 s. `extend` lists runs whose init phase did not settle in
extend_runs.txt; their sim phase carries the same run on for EXTEND_S more.

Run from a directory holding paper_grn.yaml, geo/, extra_configs/ and
INITS/world_full_grn.betse.gz; see README.md.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from basins.make_configs import LENGTHS_UM, random_bitmap
from grn_common import grn_config, yaml

HERE = Path(".")
WORLD = "world_full_grn.betse.gz"        # the 246-cell world of studies/multistability
INIT_S, EXTEND_S, SAMPLE_S = 6000.0, 6000.0, 30.0
SEEDS = range(1, 13)


def write(c, name):
    with open(HERE / f"{name}.yaml", "w", encoding="utf-8") as f:
        yaml.dump(c, f)


def write_list(filename, names):
    (HERE / filename).write_text("\n".join(names) + "\n", encoding="utf-8", newline="\n")


def start_config(name, length, seed, init_total):
    bitmap = f"geo/random_L{length}_r{seed}.png"
    mean, std = random_bitmap(length, seed, HERE / bitmap)
    print(f"{name}: bitmap mean {mean:.3f}, sd {std:.3f}")
    write(grn_config(name, asym="gradient_bitmap", bitmap=bitmap, world=WORLD,
                     init_total=init_total, sim_total=EXTEND_S, sample=SAMPLE_S, here=HERE), name)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("command", nargs="?", choices=["extend"])
    ap.add_argument("runs", nargs="*")
    a = ap.parse_args(argv)
    if not (HERE / "INITS" / WORLD).is_file():
        raise SystemExit(f"INITS/{WORLD} not found: run from the run directory (see README.md)")

    if a.command == "extend":
        if not a.runs:
            raise SystemExit("extend needs at least one run name")
        for n in a.runs:
            if not (HERE / "INITS" / f"init_{n}.betse.gz").is_file():
                raise SystemExit(f"{n}: no saved init phase to extend")
        write_list("extend_runs.txt", a.runs)
    elif a.smoke:
        # studies/multistability's perturb_grn_ic_near_uniform_1pct, first 150 s.
        write(grn_config("smoke_repeat", asym="gradient_x", slope=0.01, world=WORLD,
                         init_total=150.0, sim_total=60.0, sample=SAMPLE_S, here=HERE),
              "smoke_repeat")
        start_config("smoke_start", 100, 1, 120.0)
        write_list("smoke_runs.txt", ["smoke_repeat", "smoke_start"])
    else:
        names = []
        for length in LENGTHS_UM:
            for seed in SEEDS:
                name = f"basin2_L{length}_r{seed:02d}"
                start_config(name, length, seed, INIT_S)
                names.append(name)
        write_list("basin2_runs.txt", names)


if __name__ == "__main__":
    main()
