"""Two looks at the finished runs that were not planned: see RESULTS.md.

usage: python studies/perturbation_second_tissue/explore.py [--out explore.json]

regrowth  what each fully erased tissue looks like two minutes later
plateaus  whether the settling rule ever fired on a run that later moved on,
          over the runs of this study, of basins_second_tissue and of November

Reads the packed traces in data/raw/ only. Nothing here enters the counts of
analyze.py.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from basins_second_tissue.analyze import load_packed
from grn_endstates import RATE_TOLERANCE, SUSTAIN, depolarised
from perturbation_second_tissue.analyze import DECEMBER, ROOT, settling, study_references
from perturbation_second_tissue.design import SOURCES

PACKED = ROOT / "data" / "raw" / "betse_grn_2026-12_perturbation"
NOVEMBER = ROOT / "data" / "raw" / "betse_grn_2026-11"
TWO_MINUTES = 3           # index of the frame at 120 s


def regrowth(refs):
    out = {}
    for k in SOURCES:
        v = load_packed(PACKED / f"pert2_{k}_erase_f100__sim.csv.gz")[0]
        now = v[TWO_MINUTES]
        like = {q: float(np.corrcoef(now, r)[0, 1]) for q, r in refs.items()}
        out[k] = dict(spread_first_frame_mV=float(np.ptp(v[0])), spread_120s_mV=float(np.ptp(now)),
                      most_like=max(like, key=like.get), correlation_with_own=like[k],
                      best_correlation_with_other=max(x for q, x in like.items() if q != k),
                      cells_as_in_own=float((depolarised(now) == depolarised(refs[k])).mean()))
    names = list(refs)
    pairs = [(a, b) for i, a in enumerate(names) for b in names[i + 1:]]
    return dict(patterns=out,
                highest_correlation_between_patterns=max(
                    float(np.corrcoef(refs[a], refs[b])[0, 1]) for a, b in pairs),
                most_cells_alike_between_patterns=max(
                    float((depolarised(refs[a]) == depolarised(refs[b])).mean()) for a, b in pairs))


def runs_with_continuations():
    for folder, pattern, follow in ((PACKED, "pert2_*__sim", "cont_{}__sim"),
                                    (DECEMBER, "basin2_*__init", "{}__sim"),
                                    (NOVEMBER, "pert_*__sim", "cont_{}__sim"),
                                    (NOVEMBER, "basin_*__init", "cont_{}__sim")):
        for p in sorted(folder.glob(f"{pattern}.csv.gz")):
            name = p.name.split("__")[0]
            v, t = load_packed(p)
            more = folder / f"{follow.format(name)}.csv.gz"
            if more.exists():
                w, u = load_packed(more)
                v, t = np.vstack([v, w]), np.concatenate([t, t[-1] + 30.0 + u])
            yield name, v, t


def plateaus():
    rows, fired = {}, []
    for name, v, t in runs_with_continuations():
        far = np.flatnonzero(np.abs(v - v[-1]).max(axis=1) > 1.0)
        if len(far) == 0 or far[-1] < SUSTAIN:
            continue                      # never left, or arrived at once
        last = far[-1]
        rate = np.abs(np.diff(v[:last + 1], axis=0)).max(axis=1) / np.diff(t[:last + 1])
        slowest = min((float(rate[i - SUSTAIN + 1:i + 1].max()), float(t[i + 1]))
                      for i in range(SUSTAIN - 1, len(rate)))
        rows[name] = dict(slowest_rate=slowest[0], at_s=slowest[1])
        if any(settling(v[:k + 1], t[:k + 1])[0] for k in range(2 * SUSTAIN, last + 1, 5)):
            fired.append(name)
    name = min(rows, key=lambda n: rows[n]["slowest_rate"])
    return dict(n_runs=len(rows), rule_fired_early=fired, slowest_run=name, **rows[name],
                margin=rows[name]["slowest_rate"] / RATE_TOLERANCE)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path)
    a = ap.parse_args(argv)
    result = dict(regrowth=regrowth(study_references()), plateaus=plateaus())
    text = json.dumps(result, indent=1)
    print(text)
    if a.out:
        a.out.write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
