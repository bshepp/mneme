"""Looks at the runs that the design did not plan. Observations to test, not findings.

usage: explore.py <runs.npz> [--out explore.json]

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


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("runs", type=Path)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    result = explore(load(a.runs))
    if a.out:
        a.out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
