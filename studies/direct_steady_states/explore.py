"""Looks that the design did not plan, made after the results were seen.

usage: explore.py <starts.npz>          # writes explore.json

1. Are December's 24 starts an ordinary draw from these 2,000?
2. Does the mix of patterns differ between fine and coarse starts?
3. The chance baseline of the second-tissue perturbation study, with the
   shares measured here in place of those from 24 starts.
4. Do patterns that random starts reach often regrow more often after erasure?
5. Are the states also stable and at rest in BETSE's form of the equations?
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import chi2_contingency, mannwhitneyu

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import solver  # noqa: E402
from analyze import interval, load, name_groups, references  # noqa: E402

# December's outcomes, (25 um, 100 um), from studies/basins_second_tissue/RESULTS.md.
DECEMBER = {"new1": (2, 5), "A": (2, 4), "new6": (4, 0), "new3": (2, 1), "new2": (0, 1),
            "new4": (0, 1), "new5": (1, 0), "new7": (1, 0)}
# Full erasure, from studies/perturbation_second_tissue/RESULTS.md; new3 from known.json.
RETURNED = ("A", "B", "new4", "new6", "new7")
LEFT = ("new1", "new2", "new5", "new3")


def december_test(names, length, draws=20000, seed=0):
    """How often 12 + 12 starts drawn from the 2,000 fit them as badly as December's."""
    labels, code = np.unique(names, return_inverse=True)
    groups = [code[length == x] for x in (25, 100)]
    shares = [np.bincount(g, minlength=len(labels)) / len(g) for g in groups]
    seen = [np.array([DECEMBER.get(x, (0, 0))[k] for x in labels]) for k in (0, 1)]
    pooled = np.bincount(code) / len(code)

    def misfit(a, b):                   # chi-squared of the 24 against the pooled shares
        return float((((a + b) - 24 * pooled) ** 2 / (24 * pooled)).sum())

    def loglik(a, b):                   # against each length's own shares
        return float(sum((x * np.log(np.maximum(s, 0.5 / 1000))).sum() for x, s in zip((a, b), shares)))

    rng = np.random.default_rng(seed)
    drawn = [[np.bincount(rng.choice(g, 12, replace=False), minlength=len(labels)) for g in groups]
             for _ in range(draws)]
    ll = np.array([loglik(*d) for d in drawn])
    chi = np.array([misfit(*d) for d in drawn])
    top = np.array([(d[0] + d[1]).max() for d in drawn])
    return dict(p_likelihood=float((ll <= loglik(*seen)).mean()), p_chi2=float((chi >= misfit(*seen)).mean()),
                p_one_pattern_7_or_more=float((top >= 7).mean()))


def at_least(k, shares):
    p = np.array([1.0])
    for s in shares:
        p = np.convolve(p, [1 - s, s])
    return float(p[k:].sum())


def main(path):
    data = load(path)
    v, length = data["v_mV"], data["length"]
    names = name_groups(v, references())
    labels, first, counts = np.unique(names, return_index=True, return_counts=True)
    count = dict(zip(labels, counts))
    n = len(names)
    out = dict(december=december_test(names, length))

    table = np.array([[(names[length == x] == k).sum() for k in labels] for x in (25, 100)])
    common = table[:, table.sum(axis=0) >= 10]
    out["scale_mix"] = dict(patterns=int(common.shape[1]), p=float(chi2_contingency(common)[1]))

    share = {k: count[k] / n for k in RETURNED + LEFT}
    upper = {k: interval(int(count[k]), n)[1] for k in RETURNED + LEFT}
    out["erasure"] = {
        label: dict(expected=float(sum(s[k] for k in who)), p_5_or_more=at_least(5, [s[k] for k in who]))
        for label, s, who in (
            ("8 countable", share, RETURNED + LEFT[:3]), ("8 countable, upper limits", upper, RETURNED + LEFT[:3]),
            ("9, new3 as moved", share, RETURNED + LEFT), ("9, new3 as moved, upper limits", upper, RETURNED + LEFT))}
    u = mannwhitneyu([share[k] for k in RETURNED], [share[k] for k in LEFT], method="exact")
    out["share_and_regrowth"] = dict(returned={k: share[k] for k in RETURNED}, left={k: share[k] for k in LEFT},
                                     U=float(u.statistic), p=float(u.pvalue))

    exact, worst_shift, worst_rate = solver.Tissue(lead=0.01), 0.0, -np.inf
    for k in first:
        y = solver.newton(exact, data["anion"][k])
        worst_shift = max(worst_shift, float(np.abs(y[:exact.n] * 1e3 - v[k]).max()))
        worst_rate = max(worst_rate, float(solver.eigenvalues(exact, y)[0].real))
    ported = np.isfinite(data["port_gap_mV"])
    spread = max(float(np.ptp(v[names == k], axis=0).max()) for k in labels)
    out["states"] = dict(patterns=len(labels), all_stable_in_betse_form=worst_rate < 0,
                         shift_mV=worst_shift, spread_within_a_pattern_mV=spread,
                         reached_in_port_runs=len(set(names[ported])),
                         shared_mean_mV=[float(v[first].mean(axis=1).min()), float(v[first].mean(axis=1).max())],
                         depolarised=[int(x) for x in np.percentile(
                             [(r > 0.5 * (r.min() + r.max())).sum() for r in v[first]], [0, 100])],
                         distinct_rows_at_0p1_mV=len(np.unique(np.round(v, 1), axis=0)))
    (HERE / "explore.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
