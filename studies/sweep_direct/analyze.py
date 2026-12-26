"""The coupling sweep's results: counts per value and tissue, and the three criteria of README.md.

usage: analyze.py <dir with september.npz, T1.npz ... written by sweep.py> [--out results.json]
                  [--betse-form <file written by `sweep.py betse-form`>]

Written and committed before the runs. The summary of `--betse-form` was added after them (README.md).
"""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DIRECT = HERE.parent / "direct_steady_states"
RESULTS = ("W1", "W2", "W3")
SAME_MV, MANY, STARTS = 1.0, 10, 500
MOST_UNRESOLVED = 0.01              # above this share, a count is marked as a lower bound
PAPER = ("D", 1.0)


def by_path(name, path):
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


counting = by_path("direct_steady_states_analyze", DIRECT / "analyze.py")
sweep = by_path("sweep_direct_sweep", HERE / "sweep.py")
TISSUE_FILES = sweep.TISSUE_FILES


def label(kind, factor):
    return f"{kind}{factor:g}"


def load(path):
    with np.load(path) as f:
        return {k: f[k] for k in f.files}


def at_value(data, kind, factor):
    """What the starts at one value reached."""
    pick = (data["kind"] == kind) & np.isclose(data["factor"], factor)
    state = data["state"][pick]
    settled = state >= 0
    v = data["states_v"][state[settled]]
    uniform = np.ptp(v, axis=1) < SAME_MV if len(v) else np.zeros(0, dtype=bool)
    rows = v[~uniform]
    counts = (np.sort(np.unique(counting.group(rows, SAME_MV), return_counts=True)[1])[::-1]
              if len(rows) else np.zeros(0, dtype=int))
    n = int(counts.sum())
    slow = data["slowest"][pick][settled]
    gaps = data["port_gap"][pick]
    compared, diverged = np.isfinite(gaps), data["port_diverged"][pick]
    different = int((gaps[compared] > SAME_MV).sum())
    failed = data["failed"][pick]
    # Files from before 2026-12-25 have no outcome: there a start either settled, failed or reached the limit.
    outcome = (data["outcome"][pick] if "outcome" in data
               else np.where(settled, sweep.SETTLED, np.where(failed, sweep.FAILED, sweep.UNRESOLVED)))
    oscillating = outcome == sweep.OSCILLATING
    unresolved = int((outcome == sweep.UNRESOLVED).sum())
    swing = data["swing"][pick][oscillating] if "swing" in data else np.zeros(0)
    return dict(
        starts=int(pick.sum()), unresolved=unresolved, failed=int(failed.sum()),
        oscillating=int(oscillating.sum()), oscillating_share=float(oscillating.mean()) if pick.any() else None,
        swing_mV=[float(x) for x in np.percentile(swing, [0, 50, 100])] if len(swing) else None,
        count_is_lower_bound=bool(unresolved + int(failed.sum()) > MOST_UNRESOLVED * max(int(pick.sum()), 1)),
        uniform=int(uniform.sum()), uniform_share=float(uniform.mean()) if len(v) else None,
        patterns=len(counts), seen_once=int((counts == 1).sum()),
        estimated_patterns=counting.richness(counts) if n else 0.0,
        unseen_share=counting.unseen_share(counts) if n else None,
        largest_share=float(counts[0] / n) if n else None,
        pattern_starts=[int(c) for c in counts],
        voltage_range_mV=[float(x) for x in np.percentile(np.ptp(rows, axis=1), [0, 50, 100])] if n else None,
        time_constant_s=([float(x) for x in np.percentile(-1 / slow[~uniform], [0, 50, 100])] if n else None),
        time_constant_uniform_s=float(np.median(-1 / slow[uniform])) if uniform.any() else None,
        followed_s=[float(x) for x in np.percentile(data["seconds"][pick][settled], [50, 100])] if len(v) else None,
        betse_steps=dict(compared=int(compared.sum()), different=different, diverged=int(diverged.sum()),
                         interval=counting.interval(different, int(compared.sum())) if compared.any() else None))


def criteria(table):
    """W1 to W3 of README.md for one tissue, from its table of values."""
    low, paper, three, four = table["D0.1"], table[label(*PAPER)], table["D3"], table["D4"]
    return dict(
        W1=dict(holds=bool(low["uniform"] == low["starts"] == STARTS),
                uniform=low["uniform"], starts=low["starts"]),
        W2=dict(holds=bool(2 * three["patterns"] <= paper["patterns"]),
                at_three_times=three["patterns"], at_paper=paper["patterns"]),
        W3=dict(holds=bool(paper["patterns"] >= MANY and paper["patterns"] > low["patterns"]
                           and paper["patterns"] > four["patterns"]),
                at_tenth=low["patterns"], at_paper=paper["patterns"], at_four_times=four["patterns"]))


def check_b(data):
    """The September tissue at the paper's value against the committed end states of the same starts."""
    committed = counting.load(DIRECT / "starts.npz")
    pick = (data["kind"] == PAPER[0]) & np.isclose(data["factor"], PAPER[1])
    where = {(int(a), int(b)): k for k, (a, b) in enumerate(zip(committed["length"], committed["seed"]))}
    rows = np.array([where[int(a), int(b)] for a, b in zip(data["length"][pick], data["seed"][pick])])
    ours = np.where((data["state"][pick] >= 0)[:, None], data["states_v"][data["state"][pick]], np.nan)
    off = np.abs(ours - committed["v_mV"][rows]).max(axis=1)        # nan where either is unresolved
    same_unresolved = np.isnan(ours[:, 0]) == np.isnan(committed["v_mV"][rows][:, 0])
    return dict(starts=int(pick.sum()), compared=int(np.isfinite(off).sum()),
                worst_mV=float(np.nanmax(off)) if np.isfinite(off).any() else None,
                same_starts_unresolved=bool(same_unresolved.all()),
                passed=bool(pick.sum() == STARTS and same_unresolved.all() and np.nanmax(off) <= 1e-6))


def tissue(name, data, onset=True):
    table = {label(kind, factor): at_value(data, kind, factor) for kind, factor in sweep.values()
             if ((data["kind"] == kind) & np.isclose(data["factor"], factor)).any()}
    out = dict(cells=int(data["cells"]), values=table)
    if set(table) >= {label(*v) for v in sweep.values()}:
        out["criteria"] = criteria(table)
    if onset:
        path = TISSUE_FILES[name]
        out["onset"] = sweep.onset_of(path)
        out["uniform_state"] = {label(kind, factor): dict(zip(("growth_per_s", "growing_directions"),
                                                              sweep.growth(path, factor, kind)))
                                for kind, factor in sweep.values()}
        # Patterns found where the uniform state is itself stable: the two coexist there.
        out["patterns_beside_a_stable_uniform_state"] = {
            k: v["patterns"] for k, v in table.items()
            if out["uniform_state"][k]["growth_per_s"] < 0 and v["patterns"]}
    if name == "september":
        out["check_b"] = check_b(data)
    return out


def verdict(holds, of):
    """README.md: generally with at most one tissue against, not with three or fewer for, else mixed."""
    if holds >= of - 1:
        return "holds generally"
    return "does not hold" if holds <= of - 3 else "mixed"


def summary(tissues):
    done = {k: t for k, t in tissues.items() if "criteria" in t}
    out = {}
    for r in RESULTS:
        holds = [k for k, t in done.items() if t["criteria"][r]["holds"]]
        out[r] = dict(holds_in=holds, of=len(done), verdict=verdict(len(holds), len(done)) if len(done) == 6 else None)
    return out


def betse_form(data):
    """What the sampled oscillating starts do with BETSE's time step in the equations: counts, whole and split."""
    def count(pick):
        o, wide = data["outcome"][pick], data["range_mV"][pick] >= SAME_MV
        return dict(sampled=int(pick.sum()), oscillating=int((o == sweep.OSCILLATING).sum()),
                    settled_in_a_pattern=int(((o == sweep.SETTLED) & wide).sum()),
                    settled_uniform=int(((o == sweep.SETTLED) & ~wide).sum()),
                    unresolved=int((o == sweep.UNRESOLVED).sum()), failed=int((o == sweep.FAILED).sum()))

    labels = np.array([label(k, f) for k, f in zip(data["kind"], data["factor"])])
    both = (data["outcome"] == sweep.OSCILLATING)
    ratio = data["swing"][both] / data["plain_swing"][both]
    return dict(all=count(np.ones(len(labels), dtype=bool)),
                swing_against_the_equations=[float(x) for x in np.percentile(ratio, [0, 50, 100])] if both.any() else None,
                swing_within={"10 %": int((np.abs(ratio - 1) <= 0.10).sum()), "2 %": int((np.abs(ratio - 1) <= 0.02).sum())},
                by_value={v: count(labels == v) for v in dict.fromkeys(labels)},
                by_tissue={str(k): count(data["tissue"] == k) for k in dict.fromkeys(data["tissue"])})


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("runs", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--betse-form", type=Path)
    a = ap.parse_args()
    tissues = {name: tissue(name, load(a.runs / f"{name}.npz")) for name in TISSUE_FILES
               if (a.runs / f"{name}.npz").exists()}
    record = dict(tissues=tissues, summary=summary(tissues))
    if a.betse_form:
        with np.load(a.betse_form) as f:
            record["betse_form"] = betse_form({k: f[k] for k in f.files})
    if a.out:
        a.out.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8", newline="\n")
    for name, t in tissues.items():
        print(name, "onset", t.get("onset"), {k: (v["patterns"], v["uniform"], v["unresolved"]) for k, v in t["values"].items()})
    print(json.dumps(record["summary"], indent=1))


if __name__ == "__main__":
    main()
