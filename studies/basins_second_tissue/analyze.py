"""Analyse the second-tissue basin study by the rules fixed in README.md.

usage: python studies/basins_second_tissue/analyze.py <run_dir> [--out results.json]
       python studies/basins_second_tissue/analyze.py --packed <dir>
           [--prefix basin2_] [--ref A=<run>__<phase> ...]

The second form reads the gzipped traces written by studies/pack_runs.py.
With the November data and references it is the check of this script against
a known answer (tests/test_basins_second_tissue.py).
"""
from __future__ import annotations

import argparse
import gzip
import json
import re
import sys
from pathlib import Path

import numpy as np
from scipy.stats import beta, fisher_exact

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from grn_endstates import (DRIFT_TOLERANCE, RATE_TOLERANCE, SAME_STATE_THRESHOLD, SUSTAIN,
                           load_phase, max_diff)
from mneme.analysis.steady_state import assess_steady_state, count_distinct_states

SEPTEMBER = Path(__file__).resolve().parents[2] / "data" / "raw" / "betse_grn_2026-09"
REFERENCES = {"A": "full_grn_ic_bitmap__sim", "B": "perturb_grn_ic_near_uniform_1pct__sim"}
EXPECTED_FRAMES = 199
AMBIGUOUS_MV = 5.0        # a gap between two states below this is reported as unclear
KNOWN = ("A", "B")


def load_packed(path: Path):
    with gzip.open(path, "rt") as f:
        a = np.loadtxt(f, delimiter=",", skiprows=1)
    return a[:, 2:], a[:, 1]


def load_xy(folder: Path) -> np.ndarray:
    return np.loadtxt(folder / "cells.csv", delimiter=",", skiprows=1)[:, 1:]


def find_runs(source: Path, prefix: str, packed: bool):
    """{run: {phase: (values, times, xy or None)}} for every run with data."""
    runs: dict = {}
    if packed:
        for p in sorted(source.glob(f"{prefix}*__*.csv.gz")):
            run, phase = p.name[:-len(".csv.gz")].split("__")
            runs.setdefault(run, {})[phase] = (*load_packed(p), None)
    else:
        for d in sorted((source / "RESULTS").glob(f"{prefix}*")):
            for phase in ("init", "sim"):
                if any((d / phase / "Vmem2D_TextExport").glob("Vmem2D_*.csv")):
                    v, t, x, y = load_phase(d, phase, 30.0)
                    runs.setdefault(d.name, {})[phase] = (v, t, np.column_stack([x, y]))
    return runs


def interval(k: int, n: int) -> list[float]:
    """Exact (Clopper-Pearson) 95 % interval for a proportion."""
    if n == 0:
        return [0.0, 1.0]
    lo = 0.0 if k == 0 else float(beta.ppf(0.025, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(0.975, k + 1, n - k))
    return [lo, hi]


def analyse(runs: dict, refs: dict, xy: np.ndarray) -> dict:
    rows, ends = {}, {}
    for name, phases in runs.items():
        for v, _, cells in phases.values():
            if v.shape[1] != len(xy) or (cells is not None and not np.allclose(cells, xy, atol=2e-3)):
                raise ValueError(f"{name}: cells differ from the reference world")
        row = dict(length=int(re.search(r"_L(\d+)_", name).group(1)))
        rows[name] = row
        phase = "sim" if "sim" in phases else "init"
        v, t, _ = phases[phase]
        row.update(judged_on=phase, n_frames=len(v), start_spread=float(np.ptp(phases["init"][0][0])))
        if len(v) != EXPECTED_FRAMES:
            row["status"] = "incomplete"
            continue
        rep = assess_steady_state(v, t, rate_tolerance=RATE_TOLERANCE,
                                  drift_tolerance=DRIFT_TOLERANCE, sustain=SUSTAIN)
        row.update(status="settled" if rep.settled else "unsettled",
                   remaining_drift=rep.remaining_drift, time_constant=rep.time_constant,
                   end_mean=float(v[-1].mean()), end_spread=float(np.ptp(v[-1])),
                   distance_to={k: max_diff(v[-1], r) for k, r in refs.items()})
        ends[name] = v[-1]

    # States are defined by the references and the settled runs only.
    settled = [n for n in rows if rows[n]["status"] == "settled"]
    found = count_distinct_states([refs[k] for k in refs] + [ends[n] for n in settled],
                                  SAME_STATE_THRESHOLD)
    labels = found.labels.tolist()
    names: dict = {}
    for k, lab in zip(refs, labels):
        if lab in names:
            raise ValueError(f"references {names[lab]} and {k} are the same state")
        names[lab] = k
    n_new = 0
    for n, lab in zip(settled, labels[len(refs):]):
        if lab not in names:
            if np.ptp(ends[n]) < SAME_STATE_THRESHOLD:
                names[lab] = "uniform"
            else:
                n_new += 1
                names[lab] = f"new{n_new}"
        rows[n]["state"] = names[lab]

    reached: dict = {}
    for n in settled:
        reached.setdefault(rows[n]["state"], []).append(n)
    patterns = {s: m for s, m in reached.items() if s != "uniform"}
    n_pat = sum(len(m) for m in patterns.values())
    singles = sum(len(m) == 1 for m in patterns.values())
    by_length = {}
    for length in sorted({r["length"] for r in rows.values()}):
        s = [rows[n]["state"] for n in settled if rows[n]["length"] == length]
        s = [x for x in s if x != "uniform"]
        other = sum(x not in KNOWN for x in s)
        by_length[length] = dict(n_settled=len(s), n_not_A_or_B=other,
                                 interval_95=interval(other, len(s)), states=s)
    fisher = None
    if len(by_length) == 2:
        fisher = float(fisher_exact([[g["n_not_A_or_B"], g["n_settled"] - g["n_not_A_or_B"]]
                                     for g in by_length.values()])[1])
    return dict(
        criteria=dict(rate_tolerance=RATE_TOLERANCE, drift_tolerance=DRIFT_TOLERANCE,
                      sustain=SUSTAIN, same_state_threshold=SAME_STATE_THRESHOLD,
                      ambiguous_below=AMBIGUOUS_MV),
        runs=rows,
        counts={s: sum(r["status"] == s for r in rows.values())
                for s in ("settled", "unsettled", "incomplete")},
        n_patterns_reached=len(patterns),
        n_patterns_not_A_or_B=sum(s not in KNOWN for s in patterns),
        frequency={s: dict(n=len(m), of=n_pat, interval_95=interval(len(m), n_pat), runs=m)
                   for s, m in patterns.items()},
        chance_next_start_is_unseen=singles / n_pat if n_pat else None,
        largest_within_mV=found.largest_within, smallest_between_mV=found.smallest_between,
        grouping_clear=bool(found.smallest_between >= AMBIGUOUS_MV),
        by_length=by_length, fisher_p=fisher,
    )


def report(r: dict) -> None:
    print(f"{'run':18s} {'status':>10s} {'on':>5s} {'to go':>8s}  distances [mV]  state")
    for n, row in r["runs"].items():
        d = " ".join(f"{k} {x:6.2f}" for k, x in row.get("distance_to", {}).items())
        print(f"{n:18s} {row['status']:>10s} {row['judged_on']:>5s} "
              f"{row.get('remaining_drift', float('nan')):8.3f}  {d}  {row.get('state', '-')}")
    print(f"\n{r['counts']}")
    print(f"Patterns reached: {r['n_patterns_reached']}, "
          f"of which not A or B: {r['n_patterns_not_A_or_B']}")
    for s, f in sorted(r["frequency"].items(), key=lambda kv: -kv[1]["n"]):
        print(f"  {s:6s} {f['n']:2d} of {f['of']}  95 % interval "
              f"{f['interval_95'][0]:.2f} to {f['interval_95'][1]:.2f}")
    if r["chance_next_start_is_unseen"] is not None:
        print(f"Estimated chance that another start finds an unseen pattern: "
              f"{r['chance_next_start_is_unseen']:.2f}")
    print(f"Largest gap within a state {r['largest_within_mV']:.3f} mV, smallest between states "
          f"{r['smallest_between_mV']:.2f} mV; grouping clear: {r['grouping_clear']}")
    for length, g in r["by_length"].items():
        print(f"{length} um: {g['n_not_A_or_B']} of {g['n_settled']} settled starts "
              f"ended outside A and B")
    if r["fisher_p"] is not None:
        print(f"Fisher exact p, fine against coarse: {r['fisher_p']:.4f}")
    late = [n for n, row in r["runs"].items() if row["status"] != "settled"]
    if late:
        print("Not counted (extend or re-run): " + " ".join(late))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("run_dir", type=Path, nargs="?")
    ap.add_argument("--packed", type=Path)
    ap.add_argument("--prefix", default="basin2_")
    ap.add_argument("--ref", nargs="*", default=[], metavar="LABEL=RUN__PHASE")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args(argv)
    if (a.run_dir is None) == (a.packed is None):
        ap.error("give either a run directory or --packed <dir>")
    ref_files = dict(s.split("=", 1) for s in a.ref) or REFERENCES
    ref_dir = a.packed if a.ref else SEPTEMBER
    refs = {k: load_packed(ref_dir / f"{f}.csv.gz")[0][-1] for k, f in ref_files.items()}
    runs = find_runs(a.packed or a.run_dir, a.prefix, a.packed is not None)
    if not runs:
        raise SystemExit("no runs found")
    result = analyse(runs, refs, load_xy(ref_dir))
    report(result)
    if a.out:
        a.out.write_text(json.dumps(result, indent=1, default=float) + "\n", encoding="utf-8")
        print(f"\nWrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
