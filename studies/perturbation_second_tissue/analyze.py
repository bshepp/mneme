"""Analyse the second-tissue perturbation study by the rules fixed in README.md.

usage: python studies/perturbation_second_tissue/analyze.py <run_dir> [--out results.json]
       python studies/perturbation_second_tissue/analyze.py --packed <dir> [--out ...]

The second form reads the gzipped traces written by studies/pack_runs.py. The
size of each change to the Anion comes from perturbations.json, looked for in
the same directory. The check of this script against a known answer, the
second round of studies/perturbation, is tests/test_perturbation_second_tissue.py.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import fisher_exact

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from basins_second_tissue.analyze import (AMBIGUOUS_MV, SEPTEMBER, find_runs, interval,
                                          load_packed, load_xy)
from grn_endstates import (DRIFT_TOLERANCE, RATE_TOLERANCE, SAME_STATE_THRESHOLD, SUSTAIN,
                           max_diff)
from mneme.analysis.steady_state import assess_steady_state, count_distinct_states
from perturbation_second_tissue.design import DISTURBANCES, SOURCES

ROOT = Path(__file__).resolve().parents[2]
DECEMBER = ROOT / "data" / "raw" / "betse_grn_2026-12"
STARTS = ROOT / "studies" / "basins_second_tissue" / "results.json"
FRAMES = (199, 199)       # frames of a complete run and of a complete extension
PHASE_S = 6000.0          # length of a run's sim phase, where its extension starts
FIRST_NEW = 8             # new1 to new7 are known
KINDS = {label: kind for label, kind, _ in DISTURBANCES}
STILL_MV = 0.01           # a run moving less than this over its final half has stopped
OFTEN = 3                 # starts, of 24, from which a pattern counts as often reached


def split_name(run: str, prefix: str) -> tuple[str, str]:
    pattern, label = run[len(prefix):].split("_", 1)
    return pattern, label


def stays_below(d: np.ndarray, t: np.ndarray, threshold: float) -> float | None:
    """First sampled time after which d stays below the threshold, or None."""
    above = np.flatnonzero(d >= threshold)
    if len(above) == 0:
        return float(t[0])
    return None if above[-1] == len(d) - 1 else float(t[above[-1] + 1])


def at_least(k: int, shares) -> float:
    """P(at least k successes) for independent trials with these chances."""
    dist = np.array([1.0])
    for p in shares:
        dist = np.convolve(dist, [1.0 - p, p])
    return float(dist[k:].sum())


def settling(v, t) -> tuple[bool, float | None, float]:
    """Rule 2: (settled, estimated remaining drift or None, movement over the final half)."""
    rep = assess_steady_state(v, t, rate_tolerance=RATE_TOLERANCE,
                              drift_tolerance=DRIFT_TOLERANCE, sustain=SUSTAIN)
    late = float(np.ptp(v[len(v) // 2:], axis=0).max())
    # Once a run has stopped, its last movements are rounding, and the decay
    # fitted to them means nothing.
    stopped = bool(np.all(rep.rate[-SUSTAIN:] < RATE_TOLERANCE)) and late < STILL_MV
    drift = float(rep.remaining_drift)
    return rep.settled or stopped, None if stopped or not np.isfinite(drift) else drift, late


def judge(own: str, v, t, cont, refs, frames, phase_s) -> tuple[dict, np.ndarray | None]:
    """One run by rules 1 to 4, except the naming of new patterns."""
    row = dict(pattern=own, extended=cont is not None, n_frames=len(v),
               displacement_mV=max_diff(v[0], refs[own]))
    if len(v) != frames[0] or (cont is not None and len(cont[0]) != frames[1]):
        row["outcome"] = "incomplete"
        return row, None
    last_v, last_t = (v, t) if cont is None else cont[:2]
    settled, drift, late = settling(last_v, last_t)
    if cont is not None:
        v, t = np.vstack([v, cont[0]]), np.concatenate([t, phase_s + cont[1]])
    end = v[-1]
    distance = {k: max_diff(end, r) for k, r in refs.items()}
    row.update(settled=settled, remaining_drift=drift, moved_in_final_half=late,
               distance_to=distance,
               return_time_s=stays_below(np.abs(v - refs[own]).max(axis=1), t,
                                         SAME_STATE_THRESHOLD))
    near = min(distance, key=distance.get)
    if not settled:
        row["outcome"] = "unresolved"
    elif distance[own] < SAME_STATE_THRESHOLD:
        row["outcome"], row["state"] = "returned", own
    elif distance[near] < SAME_STATE_THRESHOLD:
        row["outcome"], row["state"] = "moved", near
    elif np.ptp(end) < SAME_STATE_THRESHOLD:
        row["outcome"], row["state"] = "uniform", "uniform"
    else:
        row["outcome"] = "new pattern"
    return row, end


def analyse(runs: dict, refs: dict, xy: np.ndarray, *, starts: dict | None = None,
            changes: dict | None = None, prefix: str = "pert2_", frames=FRAMES,
            phase_s: float = PHASE_S, first_new: int = FIRST_NEW) -> dict:
    """Apply the counting rules.

    runs      {run: {"sim": (values, times, xy or None)}}, extensions as cont_<run>
    refs      {pattern: end voltage of its source run}
    starts    {pattern: (random starts that reached it, of how many)}
    changes   {pattern: {"runs": {run: size of the Anion change}}}
    """
    close = count_distinct_states(list(refs.values()), SAME_STATE_THRESHOLD)
    if close.n_states != len(refs):
        raise ValueError("two references are the same state")
    for name, phases in runs.items():
        v, _, cells = phases["sim"]
        if v.shape[1] != len(xy) or (cells is not None and not np.allclose(cells, xy, atol=2e-3)):
            raise ValueError(f"{name}: cells differ from the reference world")
    rows, ends = {}, {}
    for name in runs:
        if not name.startswith(prefix):
            continue
        own, label = split_name(name, prefix)
        v, t, _ = runs[name]["sim"]
        cont = runs.get(f"cont_{name}", {}).get("sim")
        rows[name], end = judge(own, v, t, cont, refs, frames, phase_s)
        size = (changes or {}).get(own, {}).get("runs", {}).get(name, {})
        rows[name].update({**size, "label": label, "kind": KINDS[label]})
        if end is not None and rows[name]["settled"]:
            ends[name] = end

    # Rule 4: number the patterns that match no reference.
    fresh = [n for n in ends if rows[n]["outcome"] == "new pattern"]
    if fresh:
        labels = count_distinct_states([ends[n] for n in fresh], SAME_STATE_THRESHOLD).labels
        for n, lab in zip(fresh, labels.tolist()):
            rows[n]["state"] = f"new{first_new + lab}"
    # Rule 6: how clear the grouping is, over references and settled runs.
    found = count_distinct_states(list(refs.values()) + list(ends.values()), SAME_STATE_THRESHOLD)

    # Rule 5: a pattern counts only if its control returned.
    control = {k: rows.get(f"{prefix}{k}_ctrl", {}).get("outcome", "missing") for k in refs}
    interpreted = [k for k in refs if control[k] == "returned"]
    result = dict(
        criteria=dict(rate_tolerance=RATE_TOLERANCE, drift_tolerance=DRIFT_TOLERANCE,
                      sustain=SUSTAIN, same_state_threshold=SAME_STATE_THRESHOLD,
                      still_below=STILL_MV, ambiguous_below=AMBIGUOUS_MV),
        runs=rows, control=control, interpreted=interpreted,
        needs_extension=[n for n, r in rows.items()
                         if r["outcome"] == "unresolved" and not r["extended"]],
        incomplete=[n for n, r in rows.items() if r["outcome"] == "incomplete"],
        smallest_reference_distance_mV=close.smallest_between,
        largest_within_mV=found.largest_within, smallest_between_mV=found.smallest_between,
        grouping_clear=bool(found.smallest_between >= AMBIGUOUS_MV),
    )

    def tally(select):
        """{pattern: [returned, counted]} over the runs that count."""
        out = {}
        for k in interpreted:
            got = [r["outcome"] for r in rows.values() if r["pattern"] == k and select(r)
                   and r["outcome"] not in ("unresolved", "incomplete")]
            out[k] = [got.count("returned"), len(got)]
        return out

    def summary(by_pattern):
        k, n = (sum(x[i] for x in by_pattern.values()) for i in (0, 1))
        return dict(returned=k, of=n, interval_95=interval(k, n), by_pattern=by_pattern)

    result["noise"] = summary(tally(lambda r: r["kind"] == "noise"))
    for label in ("erase_f50", "erase_f100"):
        result[label] = summary(tally(lambda r, label=label: r["label"] == label))
    result["left"] = {n: r["state"] for n, r in rows.items()
                      if r["outcome"] in ("moved", "new pattern", "uniform")}

    if starts is not None:
        counted = [k for k, (_, n) in result["erase_f100"]["by_pattern"].items() if n]
        returned = result["erase_f100"]["returned"]
        share = [starts[k][0] / starts[k][1] for k in counted]
        upper = [interval(*starts[k])[1] for k in counted]
        needed = [k for k in range(len(counted) + 1) if at_least(k, share) < 0.05]
        result["erase_f100"]["chance"] = dict(
            patterns=counted, expected_returns=float(sum(share)),
            p_at_least_observed=at_least(returned, share),
            p_with_shares_at_upper_limit=at_least(returned, upper),
            returns_needed=needed[0] if needed else None)
        often = [k for k in counted if starts[k][0] >= OFTEN]
        once = [k for k in counted if starts[k][0] == 1]
        back = {k: result["erase_f100"]["by_pattern"][k][0] for k in counted}
        table = [[sum(back[k] for k in g), len(g) - sum(back[k] for k in g)]
                 for g in (often, once)]
        result["often_against_once"] = dict(
            often=often, once=once, returned_and_not=table,
            fisher_p=float(fisher_exact(table)[1]) if often and once else None)
    return result


def study_references() -> dict:
    folder = {"basins": DECEMBER, "september": SEPTEMBER}
    return {k: load_packed(folder[where] / f"{run}__{phase}.csv.gz")[0][-1]
            for k, (where, run, phase) in SOURCES.items()}


def study_starts() -> dict:
    """How many of the 24 random starts reached each pattern."""
    r = json.loads(STARTS.read_text(encoding="utf-8"))
    n = r["counts"]["settled"]
    return {k: (r["frequency"].get(k, {"n": 0})["n"], n) for k in SOURCES}


def report(r: dict) -> None:
    print(f"{'run':28s} {'moved by':>8s} {'own end':>8s} {'late':>7s} {'back at':>8s}  outcome")
    for n, row in r["runs"].items():
        own = row.get("distance_to", {}).get(row["pattern"], float("nan"))
        back = row.get("return_time_s")
        print(f"{n:28s} {row['displacement_mV']:8.2f} {own:8.3f} "
              f"{row.get('moved_in_final_half', float('nan')):7.3f} "
              f"{'-' if back is None else f'{back:.0f} s':>8s}  {row['outcome']}"
              + (f" to {row['state']}" if n in r["left"] else "")
              + (" (extended)" if row["extended"] else ""))
    skipped = {k: c for k, c in r["control"].items() if c != "returned"}
    if skipped:
        print(f"\nNot interpreted, control did not return: {skipped}")
    print()
    for key in ("noise", "erase_f50", "erase_f100"):
        s = r[key]
        print(f"{key:10s} returned {s['returned']} of {s['of']}, 95 % interval "
              f"{s['interval_95'][0]:.2f} to {s['interval_95'][1]:.2f}")
    if "chance" in r["erase_f100"]:
        c = r["erase_f100"]["chance"]
        print(f"Full erasure against chance: {c['expected_returns']:.2f} returns expected, "
              f"{c['returns_needed']} needed; p = {c['p_at_least_observed']:.3f}, "
              f"with shares at their upper limit {c['p_with_shares_at_upper_limit']:.3f}")
        o = r["often_against_once"]
        print(f"Often against once reached: {o['returned_and_not']}, Fisher p = {o['fisher_p']}")
    print(f"Largest gap within a state {r['largest_within_mV']:.3f} mV, smallest between states "
          f"{r['smallest_between_mV']:.2f} mV; grouping clear: {r['grouping_clear']}")
    if r["needs_extension"]:
        print("To extend once: " + " ".join(r["needs_extension"]))
    if r["incomplete"]:
        print("To run again: " + " ".join(r["incomplete"]))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("run_dir", type=Path, nargs="?")
    ap.add_argument("--packed", type=Path)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args(argv)
    if (a.run_dir is None) == (a.packed is None):
        ap.error("give either a run directory or --packed <dir>")
    source = a.packed or a.run_dir
    runs = {**find_runs(source, "pert2_", a.packed is not None),
            **find_runs(source, "cont_pert2_", a.packed is not None)}
    if not runs:
        raise SystemExit("no runs found")
    changes = json.loads((source / "perturbations.json").read_text(encoding="utf-8"))
    absent = sorted({n for k in changes.values() for n in k["runs"]} - set(runs))
    result = analyse(runs, study_references(), load_xy(DECEMBER), starts=study_starts(),
                     changes=changes)
    result["absent"] = absent
    report(result)
    if absent:
        print(f"No data yet for {len(absent)} runs: " + " ".join(absent))
    if a.out:
        a.out.write_text(json.dumps(result, indent=1, default=float) + "\n", encoding="utf-8")
        print(f"\nWrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
