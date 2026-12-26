"""Do the results repeat? The criteria of README.md, for each tissue and overall.

usage: analyze.py <dir with T1.npz ... written by run.py> [--out results.json]

Written and committed before the runs. Each tissue is analysed by the
functions of the two September studies; this script adds the criteria R1 to
R7 and the rule for when a result repeats.

Added 2026-12-26, after the runs: the same analysis with every disturbance run
that did not settle counted as not returned (`unsettled_as_not_returned`). The
design leaves such runs out, and the answers above it are unchanged; the second
reading shows how much hangs on that rule.
"""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DIRECT, PERTURB = HERE.parent / "direct_steady_states", HERE.parent / "perturbation_direct"
TISSUES = ("T1", "T2", "T3", "T4", "T5")
RESULTS = ("R1", "R2", "R3", "R4", "R5", "R6", "R7")
MANY, ALPHA, JUNCTION_BAND = 10, 0.05, 0.05
SAME_MV = 1.0


def by_path(name, path):
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


sys.path.insert(0, str(PERTURB))                    # perturbation_direct/analyze.py imports its design
disturbed = by_path("perturbation_direct_analyze", PERTURB / "analyze.py")
counting = by_path("direct_steady_states_analyze", DIRECT / "analyze.py")


def load(path):
    with np.load(path) as f:
        return {k: f[k] for k in f.files}


# ---- one tissue ----

def starts(data):
    """What the random starts reached: the counts behind R1."""
    state = data["start_state"]
    v = data["start_states_v"]
    settled = state >= 0
    uniform = np.zeros(len(state), dtype=bool)
    uniform[settled] = np.ptp(v[state[settled]], axis=1) < SAME_MV
    rows = v[state[settled & ~uniform]]
    of = counting.group(rows, SAME_MV) if len(rows) else np.zeros(0, dtype=int)
    counts = np.sort(np.unique(of, return_counts=True)[1])[::-1] if len(rows) else np.zeros(0, dtype=int)
    n = int(counts.sum())
    gaps = data["start_port_gap"][np.isfinite(data["start_port_gap"])]
    missed = int((gaps > SAME_MV).sum())
    return dict(
        starts=len(state), unresolved=int((~settled).sum()), uniform=int(uniform.sum()),
        patterns=len(counts), counts=[int(x) for x in counts],
        seen_once=int((counts == 1).sum()), seen_twice=int((counts == 2).sum()),
        unseen_share=counting.unseen_share(counts) if n else None,
        richness=counting.richness(counts) if n else None,
        share_of_top_7=float(counts[:7].sum() / n) if n else None,
        largest_share=float(counts[0] / n) if n else None,
        count_at_threshold={str(x): len(np.unique(counting.group(rows, x))) for x in counting.THRESHOLDS_MV}
        if len(rows) else {},
        time_constant_s=[float(x) for x in np.percentile(-1 / data["start_slowest"][settled & ~uniform], [0, 50, 100])]
        if n else None,
        integrator_check=dict(starts=len(gaps), different=missed,
                              interval=list(disturbed.interval(missed, len(gaps))) if len(gaps) else None))


def weakest_noise(table):
    """R7: do the patterns that lose a run to the weakest noise differ in how often they are reached?"""
    reached = np.array([row["random_starts"] for row in table], dtype=float)
    lost = np.array([row["noise"]["0.5"] < 1 for row in table])
    r = dict(patterns_that_lose=int(lost.sum()), patterns_that_keep=int((~lost).sum()),
             testable=bool(min(lost.sum(), (~lost).sum()) >= 3),
             median_starts=[float(np.median(reached[m])) if m.any() else None for m in (lost, ~lost)])
    r["p"] = disturbed.rank_sum_exact(reached[lost], reached[~lost]) if r["testable"] else None
    return r


def criteria(start, runs, noise):
    """R1 to R7 for one tissue: True, False, or None where a result cannot be tested there."""
    q2, q3, q4 = runs["question_2"], runs["question_3"]["all"], runs["question_4"]
    arrangement, junctions = q4["steps"]["arrangement"], q4["steps"]["junctions"]
    back, gone = q3["erasure"]["median_starts"]
    return dict(
        R1=bool(start["patterns"] >= MANY),
        R2=bool(q2["counted"] > 0 and q2["p_upper"] < ALPHA),
        R3=bool(arrangement["interval"][0] > 0) if q4["testable"] else None,
        R4=bool(abs(junctions["step"]) <= JUNCTION_BAND) if q4["patterns"] else None,
        R5=bool(q3["noise"]["rho"] > 0 and q3["noise"]["p"] < ALPHA) if q3["noise"]["testable"] else None,
        R6=bool(q3["erasure"]["p"] < ALPHA and back > gone) if q3["erasure"]["testable"] else None,
        R7=bool(noise["p"] < ALPHA and noise["median_starts"][0] < noise["median_starts"][1])
        if noise["testable"] else None)


def tissue(data):
    start = starts(data)
    runs = disturbed.analyse(data)
    noise = weakest_noise(runs["table"])
    by_strength = runs["question_1"]["by_strength"]
    return dict(
        cells=int(data["cells"]), junctions=int(data["junctions"]), starts=start,
        criteria=criteria(start, runs, noise), weakest_noise=noise,
        noise_return_share={s: by_strength[s]["share"] for s in by_strength},
        erasure_depolarised=runs["question_2"], ladder_depolarised=runs["question_4"],
        erasure_polarised=runs["question_5"]["erasure"], ladder_polarised=runs["question_5"]["ladder"],
        half_erasure=runs["half_erasure"], often_reached=runs["question_3"]["all"],
        outcomes=runs["outcomes"], left_out=runs["left_out"], control_failed=runs["control_failed"],
        integrator_check=runs["integrator_check"], table=runs["table"])


def unsettled_as_not_returned(data):
    """The same runs, with each one that did not settle ending in a state that is no pattern.

    The design leaves such a run out of every count. Here it is counted, as a run that did not return.
    """
    data = dict(data)
    cells = data["pattern_v"].shape[1]
    nowhere = data["pattern_v"].min() - 100.0 - 100.0 * (np.arange(cells) % 2)   # far from every pattern, and not uniform
    data["states_v"] = np.vstack([data["states_v"], nowhere])
    data["state"] = np.where((data["state"] < 0) & ~data["failed"], len(data["states_v"]) - 1, data["state"])
    return data


def where_unsettled(data):
    """How many study runs of each kind did not settle: noise, plain erasure, and the two dealings."""
    labels = [str(x) for x in data["labels"]]
    kind = {"noise": 0, "erasure": 0, "dealt out among the untouched cells": 0, "dealt out over the tissue": 0}
    for x, state, failed in zip(data["run_label"], data["state"], data["failed"]):
        if state < 0 and not failed and not labels[x].endswith(disturbed.CLEAN):
            c = disturbed.condition(labels[x])
            kind["noise" if c.startswith("noise") else "dealt out among the untouched cells" if c.endswith("shuffle")
                 else "dealt out over the tissue" if c.endswith("scatter") else "erasure"] += 1
    return kind


def september():
    """The September tissue in the form run.py writes, from the committed files of the two studies."""
    data = load(PERTURB / "runs.npz")
    with np.load(DIRECT / "starts.npz") as f:
        data.update(start_state=f["state"], start_states_v=f["v_mV"], start_slowest=f["slowest"],
                    start_port_gap=f["port_gap_mV"], start_length=f["length"], start_seed=f["seed"])
    with np.load(DIRECT / "tissue_september.npz") as f:
        data.update(cells=np.array(len(f["volume"])), junctions=np.array(len(f["i"])))
    return data


# ---- all tissues ----

def verdict(holds, of=len(TISSUES)):
    """`holds` counts the tissues where a result holds; one where it cannot be tested does not count."""
    return "repeats" if holds >= of - 1 else "does not repeat" if holds <= of - 3 else "mixed"


def pooled_erasure(tissues, which):
    """All tissues' patterns together, against their own measured chance shares. Not a criterion."""
    returned = sum(t[which]["returned"] for t in tissues)
    counted = sum(t[which]["counted"] for t in tissues)
    kind = "erase_depol" if which == "erasure_depolarised" else "erase_pol"
    chance, upper = [], []
    for t in tissues:
        for row in t["table"]:
            if row[kind] is None:
                continue
            share = row[f"{kind}_scatter"]
            chance.append(share)
            upper.append(disturbed.interval(int(round(share * 30)), 30)[1])
    return dict(returned=returned, counted=counted, chance_expected=float(np.sum(chance)),
                p=disturbed.at_least(returned, chance), chance_expected_upper=float(np.sum(upper)),
                p_upper=disturbed.at_least(returned, upper))


def summary(by_tissue):
    names = list(by_tissue)
    overall = {}
    for r in RESULTS:
        marks = [by_tissue[k]["criteria"][r] for k in names]
        holds = sum(m is True for m in marks)
        overall[r] = dict(holds=holds, fails=sum(m is False for m in marks),
                          untestable=sum(m is None for m in marks), verdict=verdict(holds, len(names)),
                          by_tissue=dict(zip(names, marks)))
    tissues = list(by_tissue.values())
    return dict(tissues=len(names), results=overall,
                pooled=dict(erasure_depolarised=pooled_erasure(tissues, "erasure_depolarised"),
                            erasure_polarised=pooled_erasure(tissues, "erasure_polarised")))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("folder", type=Path)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    data = {k: load(a.folder / f"{k}.npz") for k in TISSUES}
    by_tissue = {k: tissue(data[k]) for k in TISSUES}
    counted = {k: tissue(unsettled_as_not_returned(data[k])) for k in TISSUES}
    result = dict(summary=summary(by_tissue), tissues=by_tissue, september=tissue(september()),
                  unsettled_as_not_returned=dict(
                      summary=summary(counted), where={k: where_unsettled(data[k]) for k in TISSUES},
                      tissues={k: {x: v for x, v in t.items() if x != "table"} for k, t in counted.items()}))
    if a.out:
        a.out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8", newline="\n")
    brief = {k: {x: v for x, v in t.items() if x != "table"} for k, t in by_tissue.items()}
    print(json.dumps(dict(summary=result["summary"], tissues=brief,
                          september_criteria=result["september"]["criteria"],
                          unsettled_as_not_returned=result["unsettled_as_not_returned"]["summary"]["results"]), indent=1))


if __name__ == "__main__":
    main()
