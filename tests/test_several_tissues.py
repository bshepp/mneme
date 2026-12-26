"""The criteria and the per-tissue pipeline of studies/several_tissues."""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

STUDY = Path(__file__).resolve().parents[1] / "studies" / "several_tissues"


def by_path(name):
    spec = importlib.util.spec_from_file_location(f"several_tissues_{name}", STUDY / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


an = by_path("analyze")
run = by_path("run")


# ---- the rule for repeating ----

def test_verdict():
    assert [an.verdict(k) for k in range(6)] == ["does not repeat"] * 3 + ["mixed", "repeats", "repeats"]


def runs_like(p_upper=0.001, low=0.2, junction=0.0, rho=0.8, p_noise=0.001, p_erasure=0.01, medians=(40, 8),
              testable=True, patterns=20):
    return dict(
        question_2=dict(counted=patterns, p_upper=p_upper),
        question_3=dict(all=dict(noise=dict(testable=testable, rho=rho, p=p_noise),
                                 erasure=dict(testable=testable, p=p_erasure, median_starts=list(medians)))),
        question_4=dict(testable=testable, patterns=patterns,
                        steps=dict(arrangement=dict(interval=[low, 0.5]), junctions=dict(step=junction))))


def test_criteria_on_made_up_results():
    start = dict(patterns=20)
    noise = dict(testable=True, p=0.01, median_starts=[3.0, 60.0])
    assert an.criteria(start, runs_like(), noise) == {r: True for r in an.RESULTS}
    assert an.criteria(dict(patterns=9), runs_like(), noise)["R1"] is False
    assert an.criteria(start, runs_like(p_upper=0.2), noise)["R2"] is False
    assert an.criteria(start, runs_like(low=-0.01), noise)["R3"] is False
    assert an.criteria(start, runs_like(junction=-0.06), noise)["R4"] is False
    assert an.criteria(start, runs_like(junction=0.05), noise)["R4"] is True
    assert an.criteria(start, runs_like(rho=-0.8), noise)["R5"] is False          # the wrong direction
    assert an.criteria(start, runs_like(p_noise=0.06), noise)["R5"] is False
    assert an.criteria(start, runs_like(medians=(8, 40)), noise)["R6"] is False   # the wrong direction
    assert an.criteria(start, runs_like(p_erasure=0.2), noise)["R6"] is False
    assert an.criteria(start, runs_like(), dict(testable=True, p=0.01, median_starts=[60.0, 3.0]))["R7"] is False
    untestable = an.criteria(start, runs_like(testable=False), dict(testable=False, p=None, median_starts=[None, 5.0]))
    assert [untestable[r] for r in ("R3", "R5", "R6", "R7")] == [None] * 4
    assert untestable["R1"] and untestable["R2"] and untestable["R4"]


def test_weakest_noise():
    def table(lost, kept):
        return ([dict(random_starts=x, noise={"0.5": 0.7}) for x in lost]
                + [dict(random_starts=x, noise={"0.5": 1.0}) for x in kept])
    r = an.weakest_noise(table([1, 2, 3, 4], [50, 60, 70, 80, 90, 100]))
    assert r["testable"] and r["p"] == pytest.approx(2 / 210) and r["median_starts"] == [2.5, 75.0]
    r = an.weakest_noise(table([1, 2], [50, 60, 70]))
    assert not r["testable"] and r["p"] is None and r["patterns_that_lose"] == 2
    r = an.weakest_noise(table([], [50, 60, 70]))
    assert not r["testable"] and r["median_starts"][0] is None


def test_summary_counts_untestable_as_not_holding():
    def one(marks):
        table = [dict(erase_depol=1.0, erase_depol_scatter=0.1, erase_pol=None, erase_pol_scatter=0.0)]
        return dict(criteria=dict(zip(an.RESULTS, marks)), table=table,
                    erasure_depolarised=dict(returned=1, counted=1), erasure_polarised=dict(returned=0, counted=0))
    tissues = {k: one([True, True, True, True, True, k != "T1", None if k in ("T1", "T2") else True])
               for k in an.TISSUES}
    s = an.summary(tissues)
    assert s["results"]["R1"]["verdict"] == "repeats" and s["results"]["R6"]["verdict"] == "repeats"
    assert s["results"]["R7"] == dict(holds=3, fails=0, untestable=2, verdict="mixed",
                                      by_tissue=dict(T1=None, T2=None, T3=True, T4=True, T5=True))
    pooled = s["pooled"]["erasure_depolarised"]
    assert (pooled["returned"], pooled["counted"]) == (5, 5) and pooled["p"] == pytest.approx(0.1 ** 5)
    assert s["pooled"]["erasure_polarised"]["counted"] == 0


# ---- the five tissues ----

@pytest.mark.parametrize("k", an.TISSUES)
def test_tissue_files_are_whole_and_share_the_september_constants(k):
    t, september = run.solver.Tissue(STUDY / "tissues" / f"{k}.npz"), run.solver.Tissue()
    assert 240 <= t.n <= 260 and t.n != september.n
    pairs = set(zip(t.i.tolist(), t.j.tolist()))
    assert len(pairs) == t.m and all(a != b and (b, a) not in pairs for a, b in pairs)   # each junction once
    assert np.bincount(np.r_[t.i, t.j], minlength=t.n).min() >= 1                        # no cell alone
    assert (t.volume > 0).all() and (t.area > 0).all() and np.ptp(t.v_start) == 0
    assert t.bitmap_map.shape == (t.n, t.grid[0] * t.grid[1])
    assert t.bitmap_map.sum(axis=1) == pytest.approx(1.0)
    for name in ("E_K", "K_half", "cm", "dt", "D", "length", "z", "volts", "production", "decay",
                 "gj_lamb", "gj_a1", "gj_a2", "gj_vth", "gj_min", "c_unit"):
        assert getattr(t, name) == getattr(september, name), name
    assert t.E_L == pytest.approx(september.E_L, rel=1e-12)
    assert t.G_K.mean() == pytest.approx(september.G_K.mean(), rel=0.02)
    # The uniform state rests where September's does: the same cell model.
    assert run.solver.rest(t, np.ones(t.n))[:t.n].mean() == pytest.approx(
        run.solver.rest(september, np.ones(september.n))[:september.n].mean(), abs=1e-4)


def test_the_five_tissues_differ():
    centres = [np.load(STUDY / "tissues" / f"{k}.npz")["centres"] for k in an.TISSUES]
    assert len({c.shape for c in centres} | {c.tobytes() for c in centres}) > len(centres)
    assert len({c.tobytes() for c in centres}) == len(centres)


def test_committed_check_a_passed():
    a = json.loads((STUDY / "check_a.json").read_text(encoding="utf-8"))
    assert a["passed"]
    for k in an.TISSUES:
        assert a[k]["samples"] == 199 and a[k]["worst_mV"] <= 0.01 and a[k]["start_uniform_voltage"]
        assert a[k]["voltage_range_at_end_mV"] > 20          # a pattern formed, so the check had something to follow


# ---- check b of the design: the code against September ----

@pytest.fixture(scope="module")
def september():
    return an.tissue(an.september())


def test_september_passes_every_criterion(september):
    assert september["criteria"] == {r: True for r in an.RESULTS}
    assert (september["cells"], september["junctions"]) == (246, 651)
    start = september["starts"]
    assert start["patterns"] == 33 and start["counts"][:3] == [397, 267, 212] and start["starts"] == 2000
    assert start["seen_once"] == 5 and start["richness"] == pytest.approx(36.3, abs=0.05)
    assert september["erasure_depolarised"]["returned"] == 14
    assert september["weakest_noise"]["patterns_that_lose"] == 7
    committed = json.loads((STUDY.parent / "perturbation_direct" / "results.json").read_text(encoding="utf-8"))
    assert september["often_reached"]["noise"]["rho"] == pytest.approx(committed["question_3"]["all"]["noise"]["rho"])
    assert september["ladder_depolarised"]["mean_return_share"] == pytest.approx(
        committed["question_4"]["mean_return_share"])


def test_patterns_and_runs_of_september_come_out_as_committed():
    t = run.solver.Tissue()
    data = run.counting.load(run.DIRECT / "starts.npz")
    known = run.patterns(t, data["v_mV"], data["anion"])
    with np.load(run.PERTURB / "runs.npz") as f:
        committed = {k: f[k] for k in f.files}
    assert [p["name"] for p in known[:2]] == ["p01", "p02"] and len(known) == 33
    assert [p["starts"] for p in known] == list(committed["pattern_starts"])
    assert max(np.abs(p["y"][:t.n] * 1e3 - v).max() for p, v in zip(known, committed["pattern_v"])) < 1e-9
    assert all(np.array_equal(p["depol"], d) for p, d in zip(known, committed["pattern_depol"]))
    # Two disturbance runs through this study's own path end where the committed ones did.
    run.ready(run.solver.TISSUE, known)
    labels = [str(x) for x in committed["labels"]]
    for k, label in ((0, "erase_depol"), (25, "noise_s0p5_r1")):
        r = run.disturbed_run(k, label, False)
        row = np.flatnonzero((committed["run_pattern"] == k) & (committed["run_label"] == labels.index(label)))[0]
        assert np.abs(r["v"] - committed["states_v"][committed["state"][row]]).max() < 1e-6


def test_compact_and_uniform_starts_are_handled():
    v = np.array([[1.0, 2.0], [np.nan, np.nan], [1.0, 2.0], [5.0, 5.0]])
    states, index = run.compact(v)
    assert list(index) == [0, -1, 0, 1] and states.shape == (2, 2)
    data = dict(start_state=np.array([0, -1, 0, 1, 2]),
                start_states_v=np.array([[-60.0, -20.0], [-40.0, -40.2], [-20.0, -60.0]]),
                start_slowest=np.array([-0.002, np.nan, -0.002, -0.01, -0.001]),
                start_port_gap=np.array([0.05, np.nan, np.nan, 3.0, np.nan]))
    s = an.starts(data)
    assert (s["starts"], s["unresolved"], s["uniform"], s["patterns"], s["counts"]) == (5, 1, 1, 2, [2, 1])
    assert s["integrator_check"]["different"] == 1 and s["seen_once"] == 1


# ---- the committed results ----

@pytest.fixture(scope="module")
def results():
    return json.loads((STUDY / "results.json").read_text(encoding="utf-8"))


def test_committed_results_give_the_verdicts_of_the_results_page(results):
    verdicts = {r: (x["holds"], x["verdict"]) for r, x in results["summary"]["results"].items()}
    assert verdicts == {"R1": (5, "repeats"), "R2": (5, "repeats"), "R3": (5, "repeats"), "R4": (5, "repeats"),
                        "R5": (5, "repeats"), "R6": (4, "repeats"), "R7": (3, "mixed")}
    assert [results["tissues"][k]["starts"]["patterns"] for k in an.TISSUES] == [78, 88, 49, 52, 75]
    assert [results["tissues"][k]["starts"]["unresolved"] for k in an.TISSUES] == [4, 0, 49, 203, 9]
    assert all(t["left_out"]["failed"] == 0 and not t["control_failed"] for t in results["tissues"].values())
    assert results["september"]["criteria"] == {r: True for r in an.RESULTS}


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


def test_alike_tells_a_real_difference_from_rounding():
    alike({"a": [1, 0.1 + 0.2, "x", None, True]}, {"a": [1, 0.3, "x", None, True]})
    for other in ({"a": [1, 0.3001]}, {"a": [2, 0.3]}, {"b": [1, 0.3]}, {"a": [1, 0.3, 0]}, {"a": [1, None]},
                  {"a": [1, "0.3"]}, {"a": [1, True]}, {"a": [1, [0.3]]}):
        with pytest.raises(AssertionError):
            alike({"a": [1, 0.3]}, other)


def test_committed_results_are_those_of_a_committed_run_file(results):
    # T2 is the tissue with the most patterns; its file gives the committed numbers again.
    again = json.loads(json.dumps(an.tissue(an.load(STUDY / "runs" / "T2.npz"))))
    alike(again, results["tissues"]["T2"])


def test_counting_unsettled_runs_as_not_returned_changes_no_criterion(results):
    other = results["unsettled_as_not_returned"]
    for k in an.TISSUES:
        assert other["tissues"][k]["criteria"] == results["tissues"][k]["criteria"], k
        assert other["tissues"][k]["left_out"]["unresolved"] == 0
        assert sum(other["where"][k].values()) == results["tissues"][k]["left_out"]["unresolved"]


def test_unsettled_as_not_returned_counts_the_run_and_does_not_call_it_a_return():
    data = dict(labels=np.array(["ctrl", "erase_depol"]), pattern_names=np.array(["p01"]),
                pattern_v=np.array([[-60.0, -20.0, -40.0]]), states_v=np.array([[-60.0, -20.0, -40.0]]),
                run_pattern=np.array([0, 0]), run_label=np.array([0, 1]), state=np.array([0, -1]),
                failed=np.array([False, False]))
    assert an.disturbed.outcomes(data) == ["returned", "unresolved"]
    counted = an.unsettled_as_not_returned(data)
    out = an.disturbed.outcomes(counted)
    assert out[0] == "returned" and out[1].startswith("new")
    assert list(data["state"]) == [0, -1] and len(data["states_v"]) == 1          # the run file's arrays are left alone
    assert an.where_unsettled(data) == {"noise": 0, "erasure": 1, "dealt out among the untouched cells": 0,
                                        "dealt out over the tissue": 0}
    failed = dict(data, failed=np.array([False, True]))
    assert an.disturbed.outcomes(an.unsettled_as_not_returned(failed))[1] == "failed"


def test_committed_classification_covers_every_start_that_did_not_settle(results):
    record = json.loads((STUDY / "oscillation.json").read_text(encoding="utf-8"))
    for k in an.TISSUES:
        x = record["tissues"][k]
        assert x["not_settled"] == results["tissues"][k]["starts"]["unresolved"] == x["oscillating"]
        b = x["betse"]
        assert b["steps_oscillating"] + b["steps_at_rest_at_a_pattern"] == x["not_settled"] and b["steps_neither"] == 0
        assert b["form_agrees_with_steps"] == x["not_settled"]
        with np.load(STUDY / "runs" / f"{k}.npz") as f:              # the starts are those of the run file
            unsettled = np.isnan(f["start_slowest"]) & ~f["start_failed"]
            expected = sorted(zip(f["start_length"][unsettled].tolist(), f["start_seed"][unsettled].tolist()))
        assert sorted((s["length"], s["seed"]) for s in record["starts"] if s["tissue"] == k) == expected
    by_steps = {k: x["betse"]["steps_oscillating"] for k, x in record["tissues"].items()}
    assert by_steps == {"T1": 0, "T2": 0, "T3": 47, "T4": 203, "T5": 8}
    # For the six starts BETSE itself ran, BETSE's steps in the solver give BETSE's swing and period.
    betse = json.loads((STUDY / "oscillation_betse.json").read_text(encoding="utf-8"))
    marched = {(s["tissue"], s["length"], s["seed"]): s["betse_steps"] for s in record["starts"]}
    ran = [v for v in betse.values() if isinstance(v, dict)]
    assert len(ran) == 6
    for v in ran:
        m = marched[v["tissue"], v["length"], v["seed"]]
        assert m["oscillates"] == v["betse"]["oscillates"]
        assert m["swing_mV"] == pytest.approx(v["betse"]["swing_mV"], abs=1e-3)
        if m["oscillates"]:
            assert m["period_s"] == pytest.approx(v["betse"]["period_s"], abs=0.01)
        else:
            assert m["at_a_pattern"]


# ---- the unplanned oscillation check ----

osc = by_path("oscillation")


def test_cycle_reads_a_known_oscillation():
    time = np.arange(25.0, 24000.0 + 1, 25.0)
    wave = 6.0 * np.sin(2 * np.pi * time / 2000.0)
    v = np.column_stack([-50 + wave, -40 + 0.05 * wave, np.full_like(time, -30.0)])
    found = osc.cycle(time, v)
    assert found["oscillates"] and found["cell"] == 0 and found["cells_over_1mV"] == 1
    assert found["swing_mV"] == pytest.approx(12.0, abs=0.02)
    assert found["period_s"] == pytest.approx(2000.0, abs=1.0)
    assert found["swing_ratio"] == pytest.approx(1.0, abs=0.01)


def test_cycle_does_not_call_a_dying_swing_an_oscillation():
    time = np.arange(25.0, 24000.0 + 1, 25.0)
    dying = 20.0 * np.exp(-time / 6000.0) * np.sin(2 * np.pi * time / 2000.0)
    small = 0.3 * np.sin(2 * np.pi * time / 2000.0)
    assert not osc.cycle(time, np.column_stack([-50 + dying, -40 + 0 * time]))["oscillates"]     # shrinking
    assert not osc.cycle(time, np.column_stack([-50 + small, -40 + 0 * time]))["oscillates"]     # under 1 mV


def test_a_march_in_parts_with_carry_is_the_march_taken_whole():
    solver = run.solver
    t = solver.Tissue(STUDY / "tissues" / "T3.npz")
    start = solver.begin(t, solver.anion_from_image(t, run.random_red(25, 1049)))
    whole = solver.march(t, start, 900)
    y, dv = solver.march(t, start, 350, carry=True)
    y, dv = solver.march(t, y, 550, dv=dv, carry=True)
    assert np.array_equal(y, whole)
    assert not np.array_equal(solver.march(t, solver.march(t, start, 350), 550), whole)   # what carry is for


def test_at_rest_names_the_pattern_a_still_path_ends_at():
    time = np.arange(90.0, 30000.0, 90.0)
    patterns, names = np.array([[-60.0, -20.0, -60.0], [-20.0, -60.0, -60.0]]), np.array(["p1", "p2"])
    still = np.tile(patterns[1] + [0.2, -0.3, 0.0], (len(time), 1))
    found = osc.at_rest(time, still, patterns, names)
    assert found["still"] and found["at_a_pattern"] and found["nearest_pattern"] == "p2"
    assert found["nearest_worst_cell_mV"] == pytest.approx(0.3)
    far = osc.at_rest(time, still + [0.0, 2.0, 0.0], patterns, names)
    assert far["still"] and not far["at_a_pattern"]                     # at rest, but at none of the patterns
    moving = still + np.outer(0.02 * np.sin(2 * np.pi * time / 2000.0), [1.0, 0.0, 0.0])
    found = osc.at_rest(time, moving, patterns, names)
    assert not found["still"] and not found["at_a_pattern"] and found["nearest_pattern"] == "p2"


def test_stepped_path_samples_where_a_betse_run_does(monkeypatch):
    solver = run.solver
    t = solver.Tissue(STUDY / "tissues" / "T3.npz")
    start = solver.begin(t, solver.anion_from_image(t, run.random_red(25, 1049)))
    monkeypatch.setattr(osc, "RUN_S", 270.0)                            # three samples carried home
    time, v = osc.stepped_path(t, start)
    assert time == pytest.approx(t.dt * np.array([3001, 12001, 21001]))
    assert np.array_equal(v[0], solver.march(t, start, 3001)[:t.n] * 1e3)
    assert np.array_equal(v[2], solver.march(t, start, 21001)[:t.n] * 1e3)


def test_join_puts_records_together_and_refuses_a_start_twice(tmp_path):
    def start(tissue, seed, swing):
        return dict(tissue=tissue, length=25, seed=seed, swing_mV=swing, swing_before_mV=swing, swing_ratio=1.0,
                    cells_over_1mV=100, cell=3, period_s=2000.0, oscillates=swing > 1.0)

    parts = [osc.summarise([start("T1", 1185, 19.4)], {"T1": 2000}, False),
             osc.summarise([start("T4", 1002, 21.0)], {"T4": 2000}, False),
             osc.summarise([start("T4", 1001, 0.2)], {"T4": 2000}, False)]
    files = []
    for k, record in enumerate(parts):
        files.append(tmp_path / f"part{k}.json")
        files[-1].write_text(json.dumps(record), encoding="utf-8")
    out = tmp_path / "all.json"
    osc.join(type("A", (), dict(out=out, records=files)))
    joined = json.loads(out.read_text(encoding="utf-8"))
    assert [(r["tissue"], r["seed"]) for r in joined["starts"]] == [("T1", 1185), ("T4", 1001), ("T4", 1002)]
    assert joined["tissues"]["T4"] == osc.summarise(joined["starts"], {"T4": 2000}, False)["tissues"]["T4"]
    assert (joined["tissues"]["T4"]["not_settled"], joined["tissues"]["T4"]["oscillating"]) == (2, 1)
    assert joined["tissues"]["T1"]["starts"] == 2000 and "betse" not in joined["tissues"]["T1"]
    with pytest.raises(SystemExit):
        osc.join(type("A", (), dict(out=out, records=[files[1], files[1]])))
