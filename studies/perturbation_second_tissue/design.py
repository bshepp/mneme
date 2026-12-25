"""The runs of the second-tissue perturbation study, as fixed in README.md.

Needs numpy only, so that analyze.py and the tests do without BETSE and its
config reader.
"""
import numpy as np

# Pattern -> (which run directory, run, phase whose saved end state is used):
# the first settled run of each pattern in name order; see README.md.
SOURCES = {
    "A": ("basins", "basin2_L100_r04", "init"),
    "B": ("september", "perturb_grn_ic_near_uniform_1pct", "sim"),
    "new1": ("basins", "basin2_L100_r01", "sim"),
    "new2": ("basins", "basin2_L100_r02", "init"),
    "new3": ("basins", "basin2_L100_r10", "init"),
    "new4": ("basins", "basin2_L100_r12", "init"),
    "new5": ("basins", "basin2_L25_r04", "init"),
    "new6": ("basins", "basin2_L25_r05", "sim"),
    "new7": ("basins", "basin2_L25_r10", "init"),
}
# (label, kind, parameter): the second round of studies/perturbation.
DISTURBANCES = (
    [("ctrl", "ctrl", None)]
    + [(f"noise_s{str(s).replace('.', 'p')}_r{r}", "noise", (s, r))
       for s, r in [(0.5, 1), (1.0, 1), (1.0, 2)]]
    + [(f"erase_f{int(f * 100)}", "erase", f) for f in [0.5, 1.0]])


def depolarised(vm):
    """Cells above the midpoint between the lowest and the highest cell."""
    return vm > 0.5 * (vm.min() + vm.max())


def disturb(c, depol, kind, par):
    """The Anion field after a disturbance; the input is left alone."""
    c = np.array(c, dtype=float)
    if kind == "erase":
        c[depol] += par * (c[~depol].mean() - c[depol])
    elif kind == "noise":
        scale, seed = par
        c *= np.exp(scale * np.random.default_rng(seed).standard_normal(len(c)))
    elif kind != "ctrl":
        raise ValueError(f"unknown disturbance {kind}")
    return c
