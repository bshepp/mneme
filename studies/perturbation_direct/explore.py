"""Looks at the runs that the design did not plan. Observations to test, not findings.

usage: explore.py <runs.npz> [--recheck recheck.npz] [--out explore.json]

Written after the results were seen (2026-12-25).
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import binomtest, spearmanr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from analyze import RANDOM_STARTS, SAME_MV, load, outcomes  # noqa: E402
from design import CLEAN, STRENGTHS, condition, noise_label  # noqa: E402


def explore(data):
    names = [str(x) for x in data["pattern_names"]]
    labels = [str(x) for x in data["labels"]]
    out = outcomes(data)
    study = np.array([not labels[x].endswith(CLEAN) for x in data["run_label"]])
    kind = np.array([condition(labels[x]) for x in data["run_label"]])
    end = np.array([names[k] if o == "returned" else o for k, o in zip(data["run_pattern"], out)])
    random_share = data["pattern_starts"] / RANDOM_STARTS

    # 1. Where disturbed tissues end, against where random starts end.
    landing = {}
    for c in ("erase_depol_scatter", "erase_pol_scatter", "erase_depol_shuffle", "erase_pol_shuffle",
              *[condition(noise_label(s, 1)) for s in STRENGTHS]):
        ends = Counter(end[study & (kind == c)])
        n = sum(ends.values())
        share = np.array([ends.get(k, 0) / n for k in names])
        landing[c] = dict(
            runs=n, patterns_reached=len(ends), most=dict(ends.most_common(5)),
            rank_correlation_with_random_starts=float(spearmanr(share, random_share).statistic),
            share_placed_differently=float(0.5 * (np.abs(share - random_share).sum()
                                                  + sum(v for k, v in ends.items() if k not in names) / n)))

    # 2. Patterns outside the 33.
    reference = data["pattern_v"]
    strangers = []
    for s, v in enumerate(data["states_v"]):
        distance = np.abs(reference - v).max(axis=1)
        if distance.min() >= SAME_MV:
            runs = np.flatnonzero(data["state"] == s)
            strangers.append(dict(
                name=str(end[runs[0]]), runs=len(runs), nearest=names[int(distance.argmin())],
                distance_mV=float(distance.min()), time_constant_s=float(-1 / data["slowest"][runs[0]]),
                depolarised=int((v > (v.min() + v.max()) / 2).sum()), mean_mV=float(v.mean()),
                reached_from=dict(Counter(names[k] for k in data["run_pattern"][runs])),
                under=sorted({labels[x] for x in data["run_label"][runs]})))

    # 3. Erasing one half against erasing the other, pattern by pattern.
    def back(c):
        return np.array([np.any((data["run_pattern"] == k) & study & (kind == c)
                                & (np.array(out) == "returned")) for k in range(len(names))])
    depol, pol = back("erase_depol"), back("erase_pol")
    only_depol, only_pol = int((depol & ~pol).sum()), int((pol & ~depol).sum())
    halves = dict(both=int((depol & pol).sum()), depol_only=only_depol, pol_only=only_pol,
                  neither=int((~depol & ~pol).sum()),
                  p_exact=float(binomtest(only_depol, only_depol + only_pol, 0.5).pvalue),
                  displaced_30s_mV={c: float(np.median(data["displaced_30s"][study & (kind == c)]))
                                    for c in ("erase_depol", "erase_pol", "erase_depol_f50")},
                  cells_erased=dict(depol=[int(x) for x in np.percentile(data["pattern_depol"].sum(axis=1), [0, 100])]))

    # 4. Is a soft pattern (slow to return from a small push) also easy to lose?
    control = study & (kind == "ctrl")
    tau = np.array([-1 / data["slowest"][control & (data["run_pattern"] == k)][0] for k in range(len(names))])
    noise = np.array([np.mean(np.array(out)[study & (data["run_pattern"] == k)
                                           & np.char.startswith(kind, "noise")] == "returned")
                      for k in range(len(names))])
    soft = spearmanr(tau, noise)
    reach = spearmanr(random_share, noise)
    softness = dict(time_constant_s=[float(tau.min()), float(tau.max())],
                    rank_correlation_noise_return_with_time_constant=float(soft.statistic), p=float(soft.pvalue),
                    rank_correlation_noise_return_with_random_starts=float(reach.statistic),
                    rank_correlation_time_constant_with_random_starts=float(spearmanr(tau, random_share).statistic))

    # 5. How long the runs took to settle.
    settle = {c: [float(x) for x in np.percentile(data["seconds"][study & (kind == c)], [50, 100])]
              for c in ("ctrl", "noise_s0p5", "noise_s2p0", "erase_depol", "erase_depol_scatter", "erase_pol")}
    return dict(landing=landing, patterns_outside_the_33=strangers, halves=halves, softness=softness,
                settling_s=settle)


def rechecked(data, again):
    """The weakest noise with BETSE's own steps (`run.py recheck`) against the integrator's runs."""
    names = [str(x) for x in data["pattern_names"]]
    labels = [str(x) for x in data["labels"]]
    out = outcomes(data)
    integrator = {(int(k), labels[x]): (names[k] if o == "returned" else o)
                  for k, x, o in zip(data["run_pattern"], data["run_label"], out)}
    known = [(n, v) for n, v in zip(names, data["pattern_v"])]
    for s, v in enumerate(data["states_v"]):        # the patterns outside the 33, under the study's names
        if np.abs(data["pattern_v"] - v).max(axis=1).min() >= SAME_MV:
            known.append((integrator[int(data["run_pattern"][data["state"] == s][0]),
                                     labels[data["run_label"][data["state"] == s][0]]], v))
    rows, shift = [], 0.0
    for k, label, v in zip(again["run_pattern"], again["run_label"], again["v"]):
        if np.isnan(v[0]):
            end = "unresolved"
        else:
            distance = [np.abs(v - w).max() for _, w in known]
            end = known[int(np.argmin(distance))][0] if min(distance) < SAME_MV else "other"
            shift = max(shift, min(distance)) if end != "other" else shift
        rows.append((names[k], str(label), integrator[int(k), str(label)], end))
    patterns = {}
    for name in dict.fromkeys(r[0] for r in rows):
        mine = [r for r in rows if r[0] == name]
        patterns[name] = dict(runs=len(mine), returned_integrator=sum(r[2] == name for r in mine),
                              returned_betse_steps=sum(r[3] == name for r in mine))
    return dict(runs=len(rows), same_end=sum(r[2] == r[3] for r in rows),
                unresolved=sum(r[3] == "unresolved" for r in rows),
                returned_integrator=sum(p["returned_integrator"] for p in patterns.values()),
                returned_betse_steps=sum(p["returned_betse_steps"] for p in patterns.values()),
                largest_shift_of_a_resting_state_mV=float(shift), patterns=patterns,
                different=[dict(pattern=r[0], label=r[1], integrator=r[2], betse_steps=r[3])
                           for r in rows if r[2] != r[3]],
                settling_s=[float(x) for x in np.nanpercentile(again["seconds"], [50, 100])])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("runs", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--recheck", type=Path)
    a = ap.parse_args()
    result = explore(load(a.runs))
    if a.recheck:
        result["recheck_weakest_noise"] = rechecked(load(a.runs), load(a.recheck))
    if a.out:
        a.out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
