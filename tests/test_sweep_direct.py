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
