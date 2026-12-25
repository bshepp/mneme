"""Questions 1 to 5 of README.md, from the output of `run.py study`.

usage: analyze.py <runs.npz> [--out results.json]

Written and committed before the runs.
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import beta, rankdata, spearmanr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from design import CLEAN, HALVES, LADDER, NOISE_SEEDS, STRENGTHS, condition, noise_label  # noqa: E402

SAME_MV = 1.0
RUN_ARRAYS = ("run_pattern", "run_label", "state", "failed", "port_gap", "displaced", "displaced_30s",
              "slowest", "seconds", "took")
KNOWN_NINE = ("A", "B", "new1", "new2", "new3", "new4", "new5", "new6", "new7")
FIRST_NEW = 32
STEPS = ("junctions", "arrangement", "outline")      # what each step down the ladder removes
RANDOM_STARTS = 2000
DECEMBER_NOISE = [noise_label(s, r) for s, r in ((0.5, 1), (1.0, 1), (1.0, 2))]


# ---- outcomes ----

def outcomes(data):
    """Per run: returned, the name of another pattern, newNN, uniform, unresolved or failed."""
    names, reference = [str(x) for x in data["pattern_names"]], data["pattern_v"]
    labels = [str(x) for x in data["labels"]]
    order = np.argsort([labels[x].endswith(CLEAN) for x in data["run_label"]], kind="stable")
    title, strangers = {}, []
    out = [None] * len(order)
    for run in order:            # the study's own runs name new patterns first
        own, state, failed = data["run_pattern"][run], data["state"][run], data["failed"][run]
        if failed:
            out[run] = "failed"
            continue
        if state < 0:
            out[run] = "unresolved"
            continue
        if state not in title:
            v = data["states_v"][state]
            distance = np.abs(reference - v).max(axis=1)
            if np.ptp(v) < SAME_MV:
                title[state] = "uniform"
            elif distance.min() < SAME_MV:
                title[state] = names[int(distance.argmin())]
            else:
                for k, other in enumerate(strangers):
                    if np.abs(other - v).max() < SAME_MV:
                        break
                else:
                    strangers.append(v)
                    k = len(strangers) - 1
                title[state] = f"new{FIRST_NEW + k}"
        out[run] = "returned" if title[state] == names[own] else title[state]
    return out


def interval(k, n):
    return [float(beta.ppf(0.025, k, n - k + 1)) if k else 0.0,
            float(beta.ppf(0.975, k + 1, n - k)) if k < n else 1.0]


def tally(data, out):
    """(returned, counted) per pattern and condition; runs left out are not counted."""
    labels = [str(x) for x in data["labels"]]
    n = len(data["pattern_names"])
    conditions = sorted({condition(x) for x in labels if not x.endswith(CLEAN)})
    returned = {c: np.zeros(n) for c in conditions}
    counted = {c: np.zeros(n) for c in conditions}
    for k, x, o in zip(data["run_pattern"], data["run_label"], out):
        if o not in ("failed", "unresolved") and not labels[x].endswith(CLEAN):
            c = condition(labels[x])
            counted[c][k] += 1
            returned[c][k] += o == "returned"
    return returned, counted


# ---- tests ----

def at_least(k, shares):
    """Probability of k or more returns when pattern i returns with probability shares[i]."""
    p = np.array([1.0])
    for s in shares:
        p = np.convolve(p, [1 - s, s])
    return float(p[int(k):].sum())


def rank_sum_exact(a, b):
    """Two-sided exact p of the rank-sum test, with midranks for ties."""
    ranks = np.rint(2 * rankdata(np.concatenate([a, b]))).astype(int)       # doubled: integers
    n, m, total = len(ranks), len(a), int(ranks.sum())
    ways = np.zeros((m + 1, total + 1))
    ways[0, 0] = 1
    for r in ranks:
        for size in range(min(m, n), 0, -1):
            ways[size, r:] += ways[size - 1, :total + 1 - r]
    p = ways[m] / ways[m].sum()
    sums = np.arange(total + 1)
    centre, seen = m * total / n, ranks[:m].sum()
    return float(p[np.abs(sums - centre) >= abs(seen - centre) - 1e-9].sum())


def spearman(x, y, draws=200000, seed=0):
    """Rank correlation, its p from `draws` permutations (the one used), and scipy's."""
    rx, ry = rankdata(x), rankdata(y)
    rho = float(np.corrcoef(rx, ry)[0, 1])
    rng = np.random.default_rng(seed)
    rx, ry = rx - rx.mean(), ry - ry.mean()
    scale = np.sqrt((rx**2).sum() * (ry**2).sum())
    more = 0
    for _ in range(draws // 10000):
        shuffled = rng.permuted(np.tile(ry, (10000, 1)), axis=1)
        more += int((np.abs(shuffled @ rx / scale) >= abs(rho) - 1e-12).sum())
    return rho, (more + 1) / (draws + 1), float(spearmanr(x, y).pvalue)


def holm(ps):
    """Holm's correction for the tests that could be made; None stays None."""
    made = sorted((p, k) for k, p in enumerate(ps) if p is not None)
    out, floor = list(ps), 0.0
    for rank, (p, k) in enumerate(made):
        floor = max(floor, min(1.0, (len(made) - rank) * p))
        out[k] = floor
    return out


def bootstrap(difference, draws=10000, seed=0):
    """95 % percentile interval of the mean of paired differences over patterns."""
    rng = np.random.default_rng(seed)
    means = difference[rng.integers(0, len(difference), (draws, len(difference)))].mean(axis=1)
    return [float(x) for x in np.percentile(means, [2.5, 97.5])]


# ---- questions ----

def noise(data, out, share, use):
    labels = [str(x) for x in data["labels"]]
    names = [str(x) for x in data["pattern_names"]]
    back = np.array([o == "returned" for o in out])
    kept = np.array([o not in ("failed", "unresolved") for o in out]) & use[data["run_pattern"]]
    by_strength = {}
    for s in STRENGTHS:
        runs = {r: np.isin(data["run_label"], [labels.index(noise_label(s, r))]) & kept for r in NOISE_SEEDS}
        every = np.any(list(runs.values()), axis=0)
        c = condition(noise_label(s, 1))
        by_strength[str(s)] = dict(
            returned=int(back[every].sum()), counted=int(every.sum()),
            share=float(back[every].mean()) if every.any() else None,
            patterns_all_returned=int((share[c][use] == 1).sum()),
            share_by_seed=[float(back[m].mean()) for m in runs.values() if m.any()],
            share_by_pattern=[float(np.nanmin(share[c][use])), float(np.nanmax(share[c][use]))],
            displaced_30s_mV=[float(x) for x in np.percentile(data["displaced_30s"][every], [0, 50, 100])]
            if every.any() else None)
    december = np.isin(data["run_label"], [labels.index(x) for x in DECEMBER_NOISE]) & kept \
        & np.isin(data["run_pattern"], [names.index(x) for x in KNOWN_NINE if x in names])
    return dict(by_strength=by_strength,
                december_fields=dict(returned=int(back[december].sum()), counted=int(december.sum())))


def erasure(half, share, counted, starts, use):
    """Question 2 for one half: returns against the chance level measured by scattering."""
    single, scatter = share[f"erase_{half}"], f"erase_{half}_scatter"
    ok = use & np.isfinite(single) & (counted[scatter] > 0)
    k = int(single[ok].sum())
    chance = share[scatter][ok]
    upper = np.array([interval(int(round(s * n)), int(n))[1] for s, n in zip(chance, counted[scatter][ok])])
    random = starts[ok] / RANDOM_STARTS
    return dict(
        returned=k, counted=int(ok.sum()), chance_expected=float(chance.sum()), p=at_least(k, chance),
        chance_expected_upper=float(upper.sum()), p_upper=at_least(k, upper),
        random_start_expected=float(random.sum()), p_random_start=at_least(k, random))


def ladder(half, share, use):
    """Questions 4 and 5: the mean return share at each rung, and the steps between."""
    rungs = [share[f"erase_{half}{x}"] for x in LADDER]
    ok = use & np.all(np.isfinite(rungs), axis=0)
    rungs = [r[ok] for r in rungs]
    means = [float(r.mean()) for r in rungs]
    steps = {}
    for name, above, below in zip(STEPS, rungs, rungs[1:]):
        low, high = bootstrap(above - below)
        steps[name] = dict(step=float((above - below).mean()), interval=[low, high],
                           holds_part=bool(low > 0 or high < 0))
    return dict(patterns=int(ok.sum()), mean_return_share=dict(zip(("erased", "open", "shuffle", "scatter"), means)),
                steps=steps, testable=bool(means[0] - means[-1] >= 0.2))


def often_reached(names, starts, erased, noise_share, use, only_new):
    """Question 3, on the patterns first found by the solver or on all of them."""
    pick = use & np.isfinite(erased) & np.isfinite(noise_share)
    if only_new:
        pick &= ~np.isin(names, KNOWN_NINE)
    x, e, y = starts[pick], erased[pick], noise_share[pick]
    back, gone = x[e == 1], x[e == 0]
    a = dict(returned=len(back), not_returned=len(gone), testable=min(len(back), len(gone)) >= 3,
             median_starts=[float(np.median(g)) if len(g) else None for g in (back, gone)])
    a["p"] = rank_sum_exact(back, gone) if a["testable"] else None
    most = max(Counter(np.round(y, 6)).values()) if len(y) else 0
    b = dict(testable=bool(len(y) >= 5 and most <= len(y) - 4), patterns_sharing_one_share=int(most))
    if b["testable"]:
        b["rho"], b["p"], b["p_scipy"] = spearman(x, y)
    else:
        b["rho"] = b["p"] = None
    a["holm"], b["holm"] = holm([a["p"], b["p"]])
    return dict(patterns=int(pick.sum()), erasure=a, noise=b)


def clean_starts(data, out):
    """The single runs with and without the detail of BETSE's first step: do they end alike?"""
    labels = [str(x) for x in data["labels"]]
    names = [str(x) for x in data["pattern_names"]]
    end = {(k, labels[x]): o for k, x, o in zip(data["run_pattern"], data["run_label"], out)}
    pairs = [(k, x[:-len(CLEAN)], end[k, x[:-len(CLEAN)]], o) for (k, x), o in end.items() if x.endswith(CLEAN)]
    return dict(runs=len(pairs), different=[dict(pattern=names[k], label=x, as_betse=a, at_once=b)
                                            for k, x, a, b in pairs if a != b])


def analyse(data):
    names = np.array([str(x) for x in data["pattern_names"]])
    starts = data["pattern_starts"].astype(float)
    labels = [str(x) for x in data["labels"]]
    everything = outcomes(data)
    clean = clean_starts(data, everything)
    study = np.array([not labels[x].endswith(CLEAN) for x in data["run_label"]])
    data = {k: (v[study] if k in RUN_ARRAYS else v) for k, v in data.items()}
    out = [o for o, keep in zip(everything, study) if keep]
    returned, counted = tally(data, out)
    with np.errstate(invalid="ignore"):
        share = {c: returned[c] / np.where(counted[c] > 0, counted[c], np.nan) for c in returned}
    use = share["ctrl"] == 1                    # control first
    left_out = sum(o in ("failed", "unresolved") for o in out)
    noise_back = sum(returned[condition(noise_label(s, 1))] for s in STRENGTHS)
    noise_runs = sum(counted[condition(noise_label(s, 1))] for s in STRENGTHS)
    with np.errstate(invalid="ignore"):
        noise_share = noise_back / np.where(noise_runs > 0, noise_runs, np.nan)
    gaps = data["port_gap"][np.isfinite(data["port_gap"])]
    missed = int((gaps > SAME_MV).sum())
    kinds = Counter(o if o in ("returned", "uniform", "unresolved", "failed")
                    else ("new pattern" if int(o[3:] or 0) >= FIRST_NEW and o not in names else "moved")
                    for o in out)
    result = dict(
        runs=len(out), patterns=len(names), outcomes=dict(kinds),
        left_out=dict(failed=out.count("failed"), unresolved=out.count("unresolved"),
                      share=left_out / len(out)),
        control_failed=[str(x) for x in names[~use]],
        clean_starts=clean,
        integrator_check=dict(runs=len(gaps), different=missed,
                              interval=interval(missed, len(gaps)) if len(gaps) else None),
        question_1=noise(data, out, share, use),
        question_2=erasure("depol", share, counted, starts, use),
        question_3=dict(new=often_reached(names, starts, share["erase_depol"], noise_share, use, True),
                        all=often_reached(names, starts, share["erase_depol"], noise_share, use, False)),
        question_4=ladder("depol", share, use),
        question_5=dict(erasure=erasure("pol", share, counted, starts, use), ladder=ladder("pol", share, use)),
        half_erasure=dict(returned=int(np.nansum(share["erase_depol_f50"][use])),
                          counted=int(np.isfinite(share["erase_depol_f50"][use]).sum())),
        table=[dict(pattern=str(names[k]), random_starts=int(starts[k]),
                    noise={str(s): float(share[condition(noise_label(s, 1))][k]) for s in STRENGTHS},
                    **{f"erase_{h}{x}": (None if np.isnan(share[f"erase_{h}{x}"][k])
                                         else float(share[f"erase_{h}{x}"][k]))
                       for h in HALVES for x in LADDER},
                    erase_depol_f50=None if np.isnan(share["erase_depol_f50"][k])
                    else float(share["erase_depol_f50"][k]))
               for k in range(len(names))],
        destinations={str(names[k]): {labels[x]: o for kk, x, o in zip(data["run_pattern"], data["run_label"], out)
                                      if kk == k and o != "returned"} for k in range(len(names))})
    return result


def load(path):
    with np.load(path) as f:
        return {k: f[k] for k in f.files}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("runs", type=Path)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    result = analyse(load(a.runs))
    if a.out:
        a.out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({k: v for k, v in result.items() if k not in ("table", "destinations")}, indent=1))


if __name__ == "__main__":
    main()
