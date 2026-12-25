"""Questions 3 to 5 of README.md, from the output of `study.py starts`.

usage: analyze.py <starts.npz> [--out results.json] [--compact starts.npz]

The nine known patterns come from the committed BETSE traces. The counting was
written and committed before the 2,000 starts were run (commit 6ed7f93); only
the compact file form was added later.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist, squareform
from scipy.stats import beta, fisher_exact

HERE = Path(__file__).resolve().parent
RAW = HERE.parents[1] / "data" / "raw"
SAME_MV = 1.0
THRESHOLDS_MV = (0.1, 1.0, 5.0, 10.0)
# Pattern -> committed trace whose last frame is the reference (SOURCES of the
# second-tissue perturbation study).
REFERENCES = {
    "A": "betse_grn_2026-12/basin2_L100_r04__init",
    "B": "betse_grn_2026-09/perturb_grn_ic_near_uniform_1pct__sim",
    "new1": "betse_grn_2026-12/basin2_L100_r01__sim",
    "new2": "betse_grn_2026-12/basin2_L100_r02__init",
    "new3": "betse_grn_2026-12/basin2_L100_r10__init",
    "new4": "betse_grn_2026-12/basin2_L100_r12__init",
    "new5": "betse_grn_2026-12/basin2_L25_r04__init",
    "new6": "betse_grn_2026-12/basin2_L25_r05__sim",
    "new7": "betse_grn_2026-12/basin2_L25_r10__init",
}
DECEMBER = set(REFERENCES) - {"B"}          # the eight that the 24 starts reached
DECEMBER_UNSEEN, DECEMBER_COUNT = 4 / 24, 14


def load(path):
    """The output of `study.py starts`, or its compact form from compact()."""
    with np.load(path) as f:
        data = {k: f[k] for k in f.files}
    if "state" in data:
        state = data.pop("state")
        for k in ("v_mV", "anion"):
            data[k] = data[k][state]
    return data


def compact(source, target):
    """Store each distinct state once. Every start keeps its own row number."""
    data = load(source)
    if np.isnan(data["slowest"]).any():
        raise SystemExit("unresolved starts are not covered")
    _, first, state = np.unique(data["v_mV"], axis=0, return_index=True, return_inverse=True)
    data.update(v_mV=data["v_mV"][first], anion=data["anion"][first], state=np.ravel(state))
    for k in ("took_s", "port_took_s"):
        data.pop(k, None)
    np.savez_compressed(target, **data)


def references():
    return {k: np.loadtxt(RAW / f"{f}.csv.gz", delimiter=",", skiprows=1)[-1, 2:]
            for k, f in REFERENCES.items()}


def interval(k, n):
    return (float(beta.ppf(0.025, k, n - k + 1)) if k else 0.0,
            float(beta.ppf(0.975, k + 1, n - k)) if k < n else 1.0)


def group(v, threshold):
    """Group numbers of the rows; two rows share one when the largest per-cell
    difference is below the threshold, directly or through others."""
    if len(v) == 1:
        return np.array([1])
    # Rows that agree to 0.01 mV are one state reached twice; compare those once.
    _, first, back = np.unique(np.round(v, 2), axis=0, return_index=True, return_inverse=True)
    if len(first) == 1:
        return np.ones(len(v), dtype=int)
    near = fcluster(linkage(pdist(v[first], "chebyshev"), "single"), np.nextafter(threshold, 0), "distance")
    return near[np.ravel(back)]


def unseen_share(counts):
    """Good's estimate of the chance that another start finds an unseen pattern."""
    return float((counts == 1).sum() / counts.sum())


def richness(counts):
    """Chao's bias-corrected lower estimate of the number of patterns."""
    n, once, twice = counts.sum(), (counts == 1).sum(), (counts == 2).sum()
    return float((counts > 0).sum() + (n - 1) / n * once * (once - 1) / (2 * (twice + 1)))


def how_24_do(names, length, draws=10000, seed=0):
    """What 24 starts, 12 of each length, would have said, over many draws."""
    labels, code = np.unique(names, return_inverse=True)
    share = np.bincount(code) / len(code)
    rng = np.random.default_rng(seed)
    pools = [np.flatnonzero(length == x) for x in (25, 100)]
    if min(map(len, pools)) < 100:
        return None                 # too few starts to draw from
    seen, estimated, actual, chao = [], [], [], []
    for _ in range(draws):
        pick = np.concatenate([rng.choice(p, 12, replace=False) for p in pools])
        counts = np.bincount(code[pick], minlength=len(labels))
        seen.append((counts > 0).sum())
        estimated.append(unseen_share(counts))
        actual.append(share[counts == 0].sum())
        chao.append(richness(counts))

    def spread(x):
        return [float(q) for q in np.percentile(x, [2.5, 50, 97.5])]

    return dict(patterns_seen=spread(seen), unseen_estimated=spread(estimated),
                unseen_actual=spread(actual), chao=spread(chao),
                chance_of_8_or_fewer=float(np.mean(np.array(seen) <= 8)))


def name_groups(v, ref):
    """A name per row: a known pattern, `uniform`, or new8, new9, ... in order of appearance."""
    of = group(v, SAME_MV)
    names, title, following = np.empty(len(v), dtype=object), {}, 8
    for k, g in enumerate(of):
        if g not in title:
            row = v[k]
            near = min(ref, key=lambda r: np.abs(ref[r] - row).max())
            if np.ptp(row) < SAME_MV:
                title[g] = "uniform"
            elif np.abs(ref[near] - row).max() < SAME_MV:
                title[g] = near
            else:
                title[g], following = f"new{following}", following + 1
        names[k] = title[g]
    return names.astype(str)


def outside(names, length, inside):
    """Fisher test of the share of starts ending outside `inside`, 25 against 100 um."""
    out = ~np.isin(names, list(inside))
    table = [[int((out & (length == x)).sum()), int((~out & (length == x)).sum())] for x in (25, 100)]
    return dict(table=table, p=float(fisher_exact(table)[1]),
                share_25=table[0][0] / max(sum(table[0]), 1), share_100=table[1][0] / max(sum(table[1]), 1))


def analyse(data, ref):
    settled = np.isfinite(data["slowest"])
    v, length = data["v_mV"][settled], data["length"][settled]
    names = name_groups(v, ref)
    pattern = names != "uniform"
    kept, n = names[pattern], int(pattern.sum())
    labels, first, counts = np.unique(kept, return_index=True, return_counts=True)
    order = np.lexsort((first, -counts))
    rows = v[pattern][first]
    gap = squareform(pdist(rows, "chebyshev")) if len(rows) > 1 else np.full((1, 1), np.nan)
    gaps = np.sort(gap[np.triu_indices(len(rows), 1)])
    slowest = data["slowest"][settled][pattern]
    fine = length[pattern] == 25
    table = [dict(pattern=str(labels[k]), starts=int(counts[k]), share=counts[k] / n,
                  interval=interval(int(counts[k]), n),
                  from_25um=int((fine & (kept == labels[k])).sum()),
                  from_100um=int((~fine & (kept == labels[k])).sum()),
                  time_constant_s=float(-1 / slowest[first[k]]),
                  depolarised=int((rows[k] > 0.5 * (rows[k].min() + rows[k].max())).sum()),
                  mean_mV=float(rows[k].mean())) for k in order]

    away = int((~np.isin(kept, list(DECEMBER))).sum())
    hints = {k: outside(kept, length[pattern], set(labels) - {k}) for k in ("new6", "new1")}
    ranked = sorted(hints, key=lambda k: hints[k]["p"])
    hints[ranked[0]]["holm"] = min(1.0, 2 * hints[ranked[0]]["p"])
    hints[ranked[1]]["holm"] = max(hints[ranked[0]]["holm"], hints[ranked[1]]["p"])

    both = np.isfinite(data["port_gap_mV"])
    missed = int((data["port_gap_mV"][both] > SAME_MV).sum())
    return dict(
        starts=len(settled), unresolved=int((~settled).sum()), uniform=int((~pattern).sum()),
        unresolved_starts=[[int(a), int(b)] for a, b in zip(data["length"][~settled], data["seed"][~settled])],
        integrator_check=dict(starts=int(both.sum()), different=missed,
                              interval=interval(missed, int(both.sum())) if both.any() else None),
        question_3=dict(
            patterns=len(labels), known_reached=sorted(set(labels) & set(ref)),
            known_not_reached=sorted(set(ref) - set(labels)),
            seen_once=int((counts == 1).sum()), seen_twice=int((counts == 2).sum()),
            unseen_share=unseen_share(counts), richness=richness(counts),
            count_at_threshold={str(x): len(np.unique(group(v[pattern], x))) for x in THRESHOLDS_MV},
            smallest_gaps_mV=[float(x) for x in gaps[:5]],
            time_constant_s=[float(x) for x in np.percentile(-1 / slowest[first], [0, 50, 100])]),
        question_4=dict(
            outside_decembers_eight=away / n, interval=interval(away, n),
            december_estimate=DECEMBER_UNSEEN, december_count_estimate=DECEMBER_COUNT,
            draws_of_24=how_24_do(kept, length[pattern])),
        question_5=dict(outside_A_and_B=outside(kept, length[pattern], {"A", "B"}), hints=hints),
        table=table)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("starts", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--compact", type=Path, help="also write the starts in compact form")
    a = ap.parse_args()
    if a.compact:
        compact(a.starts, a.compact)
    result = analyse(load(a.starts), references())
    if a.out:
        a.out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({**result, "table": result["table"][:25]}, indent=1))


if __name__ == "__main__":
    main()
