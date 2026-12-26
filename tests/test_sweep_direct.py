"""Tests for the coupling sweep with the direct solver (studies/sweep_direct)."""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("numba")
STUDY = Path(__file__).resolve().parents[1] / "studies" / "sweep_direct"
DIRECT = STUDY.parent / "direct_steady_states"


def by_path(name, path):
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


an = by_path("sweep_direct_analyze", STUDY / "analyze.py")
sweep = an.sweep
SEPTEMBER = DIRECT / "tissue_september.npz"


def made_up(per_value):
    """Sweep output in run()'s layout. per_value: {(kind, factor): list of end states or None}."""
    rows, states = [], []
    for (kind, factor), ends in per_value.items():
        for seed, end in enumerate(ends):
            if end is not None:
                states.append(np.asarray(end, dtype=float))
            rows.append((kind, factor, seed, -1 if end is None else len(states) - 1))
    n = len(rows)
    return dict(
        kind=np.array([r[0] for r in rows]), factor=np.array([r[1] for r in rows]),
        seed=np.array([r[2] for r in rows]), length=np.full(n, 25), state=np.array([r[3] for r in rows]),
        states_v=np.array(states), cells=np.array(4),
        slowest=np.where(np.array([r[3] for r in rows]) >= 0, -0.01, np.nan),
        seconds=np.full(n, 1000.0), port_gap=np.full(n, np.nan), port_diverged=np.zeros(n, dtype=bool),
        failed=np.zeros(n, dtype=bool), took=np.ones(n))


FLAT = [-40.0, -40.0, -40.0, -40.0]


def pattern(k):
    v = np.full(4, -60.0)
    v[k % 4] = -40.0 + 2.0 * (k // 4)        # distinct by at least 2 mV
    return v


# ---- the values ----

def test_values_and_names():
    assert len(sweep.values()) == 18 and len(set(sweep.values())) == 18
    assert sweep.named("D0.4,G3,D1") == [("D", 0.4), ("G", 3.0), ("D", 1.0)]
    with pytest.raises(KeyError):
        sweep.named("D0.45")


@pytest.mark.parametrize("kind,changed", [("D", "D"), ("G", "G_gj")])
def test_a_value_changes_one_constant_only(kind, changed):
    base, t = sweep.solver.Tissue(SEPTEMBER), sweep.tissue_at(SEPTEMBER, kind, 3.0)
    assert np.allclose(getattr(t, changed), 3.0 * getattr(base, changed), rtol=1e-14)
    for name in ("D", "G_gj", "G_L", "G_K", "E_L", "E_K", "volume", "area", "production", "decay", "length"):
        if name != changed:
            assert np.array_equal(getattr(t, name), getattr(base, name)), name


# ---- counting ----

def test_at_value_counts_patterns_uniform_and_unresolved():
    ends = [FLAT] * 3 + [pattern(0)] * 4 + [pattern(1)] * 2 + [pattern(2)] + [None] * 2
    data = made_up({("D", 1.0): ends, ("D", 0.1): [FLAT] * 5})
    data["port_gap"][:3] = [0.02, 3.0, 0.5]
    data["port_diverged"][4] = True
    r = an.at_value(data, "D", 1.0)
    assert (r["starts"], r["unresolved"], r["uniform"], r["patterns"], r["seen_once"]) == (12, 2, 3, 3, 1)
    assert r["pattern_starts"] == [4, 2, 1] and r["largest_share"] == pytest.approx(4 / 7)
    assert r["uniform_share"] == pytest.approx(3 / 10)
    assert r["count_is_lower_bound"]                     # 2 of 12 unresolved is above 1 %
    assert r["estimated_patterns"] == pytest.approx(3.0)  # one singleton adds nothing to Chao's estimate
    assert r["betse_steps"]["compared"] == 3 and r["betse_steps"]["different"] == 1
    assert r["betse_steps"]["diverged"] == 1
    low = an.at_value(data, "D", 0.1)
    assert (low["patterns"], low["uniform"], low["unresolved"]) == (0, 5, 0)
    assert low["largest_share"] is None and not low["count_is_lower_bound"]


def test_states_within_one_millivolt_are_one_pattern():
    near = pattern(0) + np.array([0.0, 0.9, 0.0, 0.0])
    r = an.at_value(made_up({("D", 1.0): [pattern(0), near, pattern(1)]}), "D", 1.0)
    assert r["patterns"] == 2


# ---- the criteria ----

def table(tenth_uniform, paper, three, four, tenth_patterns=0):
    row = lambda patterns, uniform=0: dict(patterns=patterns, uniform=uniform, starts=500)  # noqa: E731
    return {"D0.1": row(tenth_patterns, tenth_uniform), "D1": row(paper), "D3": row(three), "D4": row(four)}


def test_criteria_hold_for_november_like_results():
    c = an.criteria(table(500, 29, 6, 3))
    assert all(c[r]["holds"] for r in an.RESULTS)


def test_criteria_fail_one_at_a_time():
    assert not an.criteria(table(499, 29, 6, 3, tenth_patterns=1))["W1"]["holds"]
    c = an.criteria(table(500, 29, 15, 3))               # more than half the paper's count at three times
    assert not c["W2"]["holds"] and c["W1"]["holds"] and c["W3"]["holds"]
    assert an.criteria(table(500, 29, 14, 3))["W2"]["holds"]    # 14 is at most half of 29
    assert not an.criteria(table(500, 9, 4, 3))["W3"]["holds"]  # fewer than ten at the paper's value
    assert not an.criteria(table(500, 29, 6, 29))["W3"]["holds"]  # as many at four times


def test_verdict_over_six_tissues():
    assert [an.verdict(k, 6) for k in range(7)] == ["does not hold"] * 4 + ["mixed"] + ["holds generally"] * 2
    tissues = {f"t{k}": dict(criteria=dict(W1=dict(holds=True), W2=dict(holds=k < 4), W3=dict(holds=k < 2)))
               for k in range(6)}
    s = an.summary(tissues)
    assert (s["W1"]["verdict"], s["W2"]["verdict"], s["W3"]["verdict"]) == ("holds generally", "mixed", "does not hold")
    assert an.summary(dict(list(tissues.items())[:3]))["W1"]["verdict"] is None      # not all six yet


# ---- against the September study ----

def test_onset_of_the_september_tissue():
    onset = sweep.onset_of(SEPTEMBER, tolerance=0.005)
    assert 0.35 < onset < 0.4                    # stable at 0.35 times, unstable at 0.4 times
    assert sweep.growth(SEPTEMBER, onset - 0.01)[0] < 0 < sweep.growth(SEPTEMBER, onset + 0.01)[0]
    assert sweep.growth(SEPTEMBER, 1.0) == (pytest.approx(0.0170669, rel=1e-4), 13)


def test_a_start_at_the_papers_value_ends_as_committed_and_at_a_tenth_ends_uniform():
    committed = an.counting.load(DIRECT / "starts.npz")
    k = int(np.flatnonzero((committed["length"] == 100) & (committed["seed"] == 2001))[0])
    r = sweep.start_run(SEPTEMBER, "D", 1.0, 100, 2001, port=False)
    assert not r["failed"] and np.abs(r["v"] - committed["v_mV"][k]).max() < 1e-6
    low = sweep.start_run(SEPTEMBER, "D", 0.1, 100, 2001, port=True)
    assert np.ptp(low["v"]) < 1e-6 and low["port_gap"] < 0.01 and not low["port_diverged"]


def test_check_b_passes_on_committed_states_and_fails_on_changed_ones():
    committed = an.counting.load(DIRECT / "starts.npz")
    pick = ((committed["length"] == 25) & (committed["seed"] < 1251)) | (
        (committed["length"] == 100) & (committed["seed"] < 2251))
    settled = np.isfinite(committed["v_mV"][pick][:, 0])
    data = dict(kind=np.full(500, "D"), factor=np.ones(500), length=committed["length"][pick],
                seed=committed["seed"][pick], state=np.where(settled, np.arange(500), -1),
                states_v=np.nan_to_num(committed["v_mV"][pick]))
    assert an.check_b(data)["passed"]
    data["states_v"] = data["states_v"].copy()
    data["states_v"][7, 3] += 0.001
    b = an.check_b(data)
    assert not b["passed"] and b["worst_mV"] == pytest.approx(0.001)


def test_committed_check_a_passed():
    a = json.loads((STUDY / "check_a.json").read_text(encoding="utf-8"))
    assert a["passed"] and set(a) == {"D0.4", "D3", "G0.1", "passed"}
    for k in ("D0.4", "D3", "G0.1"):
        assert a[k]["samples"] == 199 and a[k]["worst_mV"] <= 0.01
        assert a[k]["constant_relative_difference"] <= 1e-12 and not a[k]["other_constants_that_differ"]
        assert a[k]["voltage_range_at_end_mV"] > 20          # a pattern formed, so the check had something to follow


# ---- starts that oscillate (added 2026-12-25) ----

def test_steady_swing_needs_three_full_spans_alike_and_over_a_millivolt():
    steady = [np.array([12.0, 3.0, 0.1])] * 3
    assert sweep.steady_swing(steady)
    assert not sweep.steady_swing(steady[:2])                                    # too few spans
    assert not sweep.steady_swing([np.array([0.9, 0.5, 0.1])] * 3)               # under 1 mV
    assert not sweep.steady_swing([np.array([14.0, 3.0, 0.1])] + steady[:2])     # still changing: 14 to 12
    assert not sweep.steady_swing(steady[:2] + [np.array([12.0, 3.2, 0.1])])     # one cell off by over 1 % of 12
    assert sweep.steady_swing([np.array([20.0, 1.0, 0.0])] + steady)             # only the last three count


def test_at_value_counts_oscillating_starts_apart_from_unresolved_ones():
    ends = [FLAT] * 2 + [pattern(0)] * 3 + [None] * 5
    data = made_up({("D", 3.0): ends})
    data["outcome"] = np.array([sweep.SETTLED] * 5 + [sweep.OSCILLATING] * 4 + [sweep.UNRESOLVED])
    data["swing"] = np.array([np.nan] * 5 + [12.0, 12.0, 16.0, 19.0] + [np.nan])
    r = an.at_value(data, "D", 3.0)
    assert (r["starts"], r["oscillating"], r["unresolved"], r["uniform"], r["patterns"]) == (10, 4, 1, 2, 1)
    assert r["oscillating_share"] == pytest.approx(0.4) and r["swing_mV"] == [12.0, 14.0, 19.0]
    assert r["count_is_lower_bound"]                                  # 1 of 10 unresolved
    data["outcome"][-1] = sweep.OSCILLATING
    data["swing"][-1] = 12.0
    assert not an.at_value(data, "D", 3.0)["count_is_lower_bound"]    # an oscillation is an outcome, not a gap
    old = made_up({("D", 3.0): ends})                                 # a file without outcomes, as before
    assert (an.at_value(old, "D", 3.0)["oscillating"], an.at_value(old, "D", 3.0)["unresolved"]) == (0, 5)


def test_merge_joins_the_parts_of_a_tissue(tmp_path):
    whole = {("D", 1.0): [FLAT, pattern(0), pattern(1), None], ("G", 0.3): [pattern(2), pattern(2), None]}
    parts = []
    for k, value in enumerate(whole):
        data = made_up({value: whole[value]})
        n = len(data["state"])
        data.update(outcome=np.where(data["state"] >= 0, sweep.SETTLED, sweep.OSCILLATING),
                    swing=np.where(data["state"] >= 0, np.nan, 5.0), swing_cells=np.full(n, 2))
        parts.append(tmp_path / f"part{k}.npz")
        np.savez(parts[-1], **data)
    sweep.merge(type("A", (), dict(out=tmp_path / "all.npz", parts=parts)))
    merged = an.load(tmp_path / "all.npz")
    for value in whole:
        alone = made_up({value: whole[value]})
        a, b = an.at_value(merged, *value), an.at_value(alone, *value)
        assert (a["starts"], a["patterns"], a["uniform"], a["pattern_starts"]) == \
            (b["starts"], b["patterns"], b["uniform"], b["pattern_starts"])
        assert a["oscillating"] == sum(end is None for end in whole[value])
    with pytest.raises(SystemExit):
        sweep.merge(type("A", (), dict(out=tmp_path / "twice.npz", parts=[parts[0], parts[0]])))


def test_a_start_that_oscillates_is_stopped_and_one_that_settles_ends_as_settle_ends_it():
    """T3's start with the 25 um image and seed 1049 reached 1,000,000 s unsettled in the several-tissues runs."""
    tissue = STUDY.parent / "several_tissues" / "tissues" / "T3.npz"
    r = sweep.start_run(tissue, "D", 1.0, 25, 1049, port=False)
    assert r["outcome"] == sweep.OSCILLATING and not r["failed"] and np.isnan(r["v"]).all()
    assert r["seconds"] == pytest.approx(116665.0, abs=1.0)           # ten growing spans, then three of 20,000 s
    assert r["swing"] == pytest.approx(12.3, abs=0.2) and 100 < r["swing_cells"] < 170
    t = sweep.tissue_at(tissue, "D", 1.0)
    y = sweep.solver.begin(t, sweep.solver.anion_from_image(t, sweep.random_red(25, 1001)))
    ours, reference = sweep.settle_or_cycle(t, y), sweep.solver.settle(t, y)
    assert ours[3] is None and np.array_equal(ours[0], reference[0]) and ours[2] == reference[2]


# ---- the sample of oscillating starts followed again in BETSE's form ----

def test_tissue_at_with_lead_puts_betses_time_step_into_the_equations():
    plain, form = sweep.tissue_at(SEPTEMBER, "D", 3.0), sweep.tissue_at(SEPTEMBER, "D", 3.0, lead=True)
    assert plain.lead == 0.0 and form.lead == form.dt == plain.dt
    assert form.D == plain.D == pytest.approx(3.0 * sweep.solver.Tissue(SEPTEMBER).D)


def test_sample_takes_the_first_oscillating_starts_of_each_value(tmp_path):
    data = made_up({("D", 3.0): [None, pattern(0), None, None, None], ("G", 0.3): [pattern(1), None]})
    n = len(data["state"])
    data.update(outcome=np.where(data["state"] >= 0, sweep.SETTLED, sweep.OSCILLATING),
                swing=np.where(data["state"] >= 0, np.nan, 7.0), swing_cells=np.full(n, 2))
    np.savez(tmp_path / "T2.npz", **data)
    out = tmp_path / "sample.json"
    sweep.sample(type("A", (), dict(runs=tmp_path, out=out, per=3)))
    rows = json.loads(out.read_text())
    assert [(r["tissue"], r["kind"], r["factor"]) for r in rows] == [("T2", "D", 3.0)] * 3 + [("T2", "G", 0.3)]
    oscillating = data["outcome"] == sweep.OSCILLATING
    at_three = (data["kind"] == "D") & oscillating
    assert [r["seed"] for r in rows[:3]] == [int(s) for s in data["seed"][at_three][:3]]
    assert all(r["swing_mV"] == 7.0 for r in rows)


def test_betse_form_counts_what_the_sampled_starts_do():
    done, osc, not_done = sweep.SETTLED, sweep.OSCILLATING, sweep.UNRESOLVED
    data = dict(tissue=np.array(["T1", "T1", "T1", "T2", "T2"]), kind=np.array(["D", "D", "G", "G", "G"]),
                factor=np.array([3.0, 3.0, 0.3, 0.3, 0.3]), plain_swing=np.array([10.0, 12.0, 8.0, 20.0, 5.0]),
                outcome=np.array([osc, done, done, osc, not_done]), swing=np.array([10.5, np.nan, np.nan, 19.0, np.nan]),
                range_mV=np.array([np.nan, 40.0, 0.2, np.nan, np.nan]))
    found = an.betse_form(data)
    assert found["all"] == dict(sampled=5, oscillating=2, settled_in_a_pattern=1, settled_uniform=1,
                                unresolved=1, failed=0)
    assert found["by_value"]["D3"]["oscillating"] == 1 and found["by_value"]["G0.3"]["settled_uniform"] == 1
    assert found["by_tissue"]["T2"] == dict(sampled=2, oscillating=1, settled_in_a_pattern=0, settled_uniform=0,
                                            unresolved=1, failed=0)
    assert found["swing_against_the_equations"] == pytest.approx([0.95, 1.0, 1.05])
    assert found["swing_within"] == {"10 %": 2, "2 %": 0}


# ---- the committed results ----

def alike(a, b, where="results"):
    """Equal in structure, text and whole numbers; other numbers to nine digits, since machines round differently."""
    if isinstance(a, dict):
        assert isinstance(b, dict) and a.keys() == b.keys(), where
        for k in a:
            alike(a[k], b[k], f"{where}[{k!r}]")
    elif isinstance(a, list):
        assert isinstance(b, list) and len(a) == len(b), where
        for k, (x, y) in enumerate(zip(a, b)):
            alike(x, y, f"{where}[{k}]")
    elif isinstance(a, float) or isinstance(b, float):
        assert all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in (a, b)), where
        assert a == pytest.approx(b, rel=1e-9, abs=1e-12), where
    else:
        assert a == b, where


def test_the_committed_results_say_what_the_results_page_says():
    d = json.loads((STUDY / "results.json").read_text(encoding="utf-8"))
    assert {k: d["summary"][k]["verdict"] for k in an.RESULTS} == \
        {"W1": "holds generally", "W2": "does not hold", "W3": "mixed"}
    assert sorted(d["tissues"]) == ["T1", "T2", "T3", "T4", "T5", "september"]
    september = d["tissues"]["september"]["values"]
    assert september["D1"]["patterns"] == 29                      # check b: the committed starts' count
    assert all(t["values"]["D0.1"]["uniform"] == 500 and t["values"]["G3"]["uniform"] == 500
               and t["values"]["G10"]["uniform"] == 500 for t in d["tissues"].values())
    assert all(0.33 < t["onset"] < 0.37 for t in d["tissues"].values())
    assert sum(v["failed"] for t in d["tissues"].values() for v in t["values"].values()) == 0
    form = d["betse_form"]["all"]
    assert (form["sampled"], form["oscillating"], form["settled_in_a_pattern"]) == (140, 137, 3)
    with np.load(STUDY / "betse_form.npz") as f:
        alike(json.loads(json.dumps(an.betse_form({k: f[k] for k in f.files}))), d["betse_form"])


def test_the_committed_run_files_are_the_ones_the_results_came_from():
    import hashlib

    listed = dict(reversed(line.split(" *")) for line in (STUDY / "runs.sha256").read_text().splitlines() if line)
    assert sorted(listed) == ["T1.npz", "T2.npz", "T3.npz", "T4.npz", "T5.npz", "september.npz"]
    for name, digest in listed.items():
        assert hashlib.sha256((STUDY / "runs" / name).read_bytes()).hexdigest() == digest
    data = an.load(STUDY / "runs" / "september.npz")
    d = json.loads((STUDY / "results.json").read_text(encoding="utf-8"))
    found = an.at_value(data, "D", 3.0)
    wanted = d["tissues"]["september"]["values"]["D3"]
    assert (found["patterns"], found["oscillating"], found["uniform"]) == \
        (wanted["patterns"], wanted["oscillating"], wanted["uniform"]) == (46, 65, 0)
