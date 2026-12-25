"""The runs of the direct perturbation study, as fixed in README.md.

Needs numpy only. The noise and the erasure are December's own function, so
`ctrl`, `erase_depol_f50`, `erase_depol` and the noise at 0.5 and 1.0 with
seeds 1 and 2 are the disturbances of studies/perturbation_second_tissue.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from perturbation_second_tissue.design import depolarised, disturb  # noqa: E402,F401

STRENGTHS = (0.5, 1.0, 1.5, 2.0)
NOISE_SEEDS = range(1, 11)
SHUFFLE_SEEDS = range(1, 31)
HALVES = ("depol", "pol")
LADDER = ("", "_open", "_shuffle", "_scatter")       # each rung removes one carrier


def noise_label(strength, seed):
    return f"noise_s{str(strength).replace('.', 'p')}_r{seed}"


def labels():
    """The 166 runs of one pattern."""
    out = ["ctrl"] + [noise_label(s, r) for s in STRENGTHS for r in NOISE_SEEDS] + ["erase_depol_f50"]
    for half in HALVES:
        out += [f"erase_{half}", f"erase_{half}_open"]
        out += [f"erase_{half}_{kind}_r{r}" for kind in ("shuffle", "scatter") for r in SHUFFLE_SEEDS]
    return out


def condition(label):
    """The label without its seed: the condition a run belongs to."""
    head, _, tail = label.rpartition("_r")
    return head if head and tail.isdigit() else label


def port_checked():
    """Check d: the single runs and the first seed of every random condition."""
    return [x for x in labels() if x == condition(x) or x.endswith("_r1")]


CLEAN = "@clean"


def single_runs():
    """The conditions with one run a pattern."""
    return [x for x in labels() if x == condition(x)]


def clean_runs():
    """Added 2026-12-25 (README.md): the single runs again, with the change taking
    effect at once, without the detail of BETSE's first time step."""
    return [x + CLEAN for x in single_runs()]


def disturbed(c, depol, label):
    """(The Anion field after the disturbance, whether every junction is set fully open)."""
    c = np.array(c, dtype=float)
    parts = label.split("_")
    if label == "ctrl":
        return c, False
    if parts[0] == "noise":
        return disturb(c, depol, "noise", (float(parts[1][1:].replace("p", ".")), int(parts[2][1:]))), False
    if parts[0] != "erase" or parts[1] not in HALVES:
        raise ValueError(f"unknown disturbance {label}")
    erased = depol if parts[1] == "depol" else ~depol
    rest = parts[2:]
    if rest and rest[0].startswith("f"):
        return disturb(c, erased, "erase", int(rest[0][1:]) / 100), False
    out = disturb(c, erased, "erase", 1.0)
    if not rest:
        return out, False
    if rest[0] == "open":
        return out, True
    rng = np.random.default_rng(int(rest[1][1:]))
    if rest[0] == "shuffle":            # the untouched cells' values, among themselves
        kept = np.flatnonzero(~erased)
        out[kept] = out[rng.permutation(kept)]
    elif rest[0] == "scatter":          # all values, over the whole tissue
        out = out[rng.permutation(len(out))]
    else:
        raise ValueError(f"unknown disturbance {label}")
    return out, True
