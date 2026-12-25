"""Why BETSE's own steps and the integrator part ways for new21 under the weakest noise.

usage: time_step_case.py [--out time_step_case.json]

Check d found one run of 462 that ends differently with BETSE's own steps
(RESULTS.md). This follows that start three more ways for 32,000 s each:
the equations integrated 10,000 times more tightly, BETSE's form of the
equations (its time step in the Anion flux) integrated, and the equations
without the detail of BETSE's first step. Written after the results.
"""
import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run  # noqa: E402

PATTERN, LABEL, SECONDS = "new21", "noise_s0p5_r1", 32000.0
WAYS = ("equations, 10,000 times tighter", "BETSE's form of the equations", "equations, change taking effect at once")


def follow(way):
    solver = run.solver
    t, known = run.shared()
    p = next(x for x in known if x["name"] == PATTERN)
    v0, c0, g0 = solver.split(t, p["y"])
    c, _ = run.disturbed(c0, p["depol"], LABEL)
    y = solver.begin(t, c, g0)
    if way != WAYS[2]:
        y = solver.march(t, y, 1, dv=v0[t.j] - v0[t.i], seen=c0)        # BETSE's first step
    tissue = solver.Tissue(lead=t.dt) if way == WAYS[1] else t
    for _ in range(8):
        y = solver.integrate(tissue, y, SECONDS / 8, rtol=1e-10 if way == WAYS[0] else 1e-6)
    distance = [float(np.abs(x["y"][:t.n] - y[:t.n]).max() * 1e3) for x in known]
    return dict(way=way, nearest=known[int(np.argmin(distance))]["name"], distance_mV=min(distance))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    with ProcessPoolExecutor(3) as pool:
        result = dict(pattern=PATTERN, label=LABEL, seconds=SECONDS, ends=list(pool.map(follow, WAYS)))
    if a.out:
        a.out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
