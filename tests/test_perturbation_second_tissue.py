"""The second-tissue perturbation scripts against known answers.

The second round of the November perturbation study was analysed by a
different script (studies/perturbation/analyze.py). Its published results are
the known answer here.
"""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "studies" / "perturbation_second_tissue"
NOVEMBER = ROOT / "data" / "raw" / "betse_grn_2026-11"
PUBLISHED = json.loads((ROOT / "studies" / "perturbation" / "results.json").read_text(encoding="utf-8"))
SOURCES_NOV = {"A": "settle_A__sim", "B": "settle_B__sim", "C": "cont_pert_A_toward_f50__sim",
               "D": "basin_L100_r1__init", "E": "basin_L100_r2__init", "F": "basin_L100_r4__init"}


def _load(name):
    spec = importlib.util.spec_from_file_location(f"pert2_{name}", STUDY / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


analyze = _load("analyze")
design = _load("design")


@pytest.fixture(scope="module")
def november():
    refs = {k: analyze.load_packed(NOVEMBER / f"{f}.csv.gz")[0][-1] for k, f in SOURCES_NOV.items()}
    runs = {}
    for k in "CDEF":
        runs.update(analyze.find_runs(NOVEMBER, f"pert_{k}_", packed=True))
        runs.update(analyze.find_runs(NOVEMBER, f"cont_pert_{k}_", packed=True))
    # November ran for 3,000 s, extended by 6,000 s.
    return analyze.analyse(runs, refs, analyze.load_xy(NOVEMBER), prefix="pert_",
                           frames=(99, 199), phase_s=3000.0, first_new=1)


def test_november_second_round_is_reproduced(november):
    got = {n: (r["outcome"], r.get("state")) for n, r in november["runs"].items()}
    assert len(got) == 24
    want = {f"pert_{k}_{label}": ("returned", k) for k in "CDEF"
            for label, _, _ in design.DISTURBANCES}
    want["pert_D_erase_f100"] = ("new pattern", "new1")       # D2
    want["pert_E_erase_f50"] = want["pert_E_erase_f100"] = ("new pattern", "new2")   # E2
    want["pert_F_erase_f100"] = ("moved", "A")
    # Published as returned but not settled at 3,000 s, and never extended.
    # The rules of this study leave such a run unresolved.
    for n in ("pert_C_erase_f100", "pert_F_erase_f50", "pert_F_noise_s1p0_r2"):
        want[n] = ("unresolved", None)
        assert PUBLISHED["runs"][n]["outcome"] == "returned" and not PUBLISHED["runs"][n]["settled"]
        assert november["runs"][n]["distance_to"][n.split("_")[1]] < 1.0
    assert got == want


def test_november_times_and_sizes_are_reproduced(november):
    for n, row in november["runs"].items():
        want = PUBLISHED["runs"][n]
        assert row["displacement_mV"] == pytest.approx(want["displacement_first_frame_mV"], abs=2e-4)
        assert row["return_time_s"] == want["t_return"]
    # E to E2, the closest pair in the November data.
    assert november["smallest_between_mV"] == pytest.approx(
        PUBLISHED["runs"]["cont_pert_E_erase_f50"]["d_own_end_mV"], abs=0.6)
    assert november["grouping_clear"]


def test_november_counts(november):
    assert november["interpreted"] == ["C", "D", "E", "F"]    # A and B have no run here
    assert (november["noise"]["returned"], november["noise"]["of"]) == (11, 11)
    assert (november["erase_f50"]["returned"], november["erase_f50"]["of"]) == (2, 3)
    assert (november["erase_f100"]["returned"], november["erase_f100"]["of"]) == (0, 3)


def test_noise_fields_are_those_of_november():
    # The relative change by noise does not depend on the pattern, so it can
    # be compared with the published one. November's tissue had 254 cells.
    c, depol = np.linspace(0.2, 2.0, 254), np.arange(254) > 120
    for label, kind, par in design.DISTURBANCES:
        if kind == "noise":
            rel = np.abs(design.disturb(c, depol, kind, par) - c) / c
            want = PUBLISHED["runs"][f"pert_C_{label}"]
            assert rel.max() == pytest.approx(want["anion_max_relative_change"])
            assert rel.mean() == pytest.approx(want["anion_mean_relative_change"])


def test_disturbances_change_what_they_say():
    c = np.array([2.0, 4.0, 0.2, 0.4])
    depol = design.depolarised(np.array([-37.0, -38.0, -57.0, -58.0]))
    assert depol.tolist() == [True, True, False, False]
    assert design.disturb(c, depol, "erase", 0.5) == pytest.approx([1.15, 2.15, 0.2, 0.4])
    assert design.disturb(c, depol, "erase", 1.0) == pytest.approx([0.3, 0.3, 0.2, 0.4])
    assert np.array_equal(design.disturb(c, depol, "ctrl", None), c)
    assert c.tolist() == [2.0, 4.0, 0.2, 0.4]
    with pytest.raises(ValueError):
        design.disturb(c, depol, "toward", 0.5)


def test_the_set_is_the_one_in_the_design():
    assert [label for label, _, _ in design.DISTURBANCES] == [
        "ctrl", "noise_s0p5_r1", "noise_s1p0_r1", "noise_s1p0_r2", "erase_f50", "erase_f100"]
    assert len(design.SOURCES) == 9


def test_sources_are_the_first_settled_run_of_each_pattern():
    basins = json.loads(analyze.STARTS.read_text(encoding="utf-8"))
    for k, (where, run, phase) in design.SOURCES.items():
        if k != "B":
            assert run == min(basins["frequency"][k]["runs"])
            assert (where, phase) == ("basins", basins["runs"][run]["judged_on"])
    refs = analyze.study_references()
    smallest = min(analyze.max_diff(refs[a], refs[b]) for a in refs for b in refs if a < b)
    assert smallest == pytest.approx(27.99, abs=0.01)         # as published


def test_chance_baseline_matches_the_design():
    starts = analyze.study_starts()
    assert {k: n for k, (n, _) in starts.items()} == {
        "A": 6, "B": 0, "new1": 7, "new2": 1, "new3": 3, "new4": 1, "new5": 1, "new6": 4, "new7": 1}
    share = [k / n for k, n in starts.values()]
    upper = [analyze.interval(k, n)[1] for k, n in starts.values()]
    assert sum(share) == pytest.approx(1.0)
    assert analyze.at_least(4, share) == pytest.approx(0.007, abs=5e-4)
    assert analyze.at_least(3, share) == pytest.approx(0.058, abs=5e-4)
    assert analyze.at_least(6, upper) == pytest.approx(0.019, abs=5e-4)
    assert analyze.at_least(5, upper) > 0.05
    assert analyze.at_least(2, [0.5] * 3) == pytest.approx(0.5)


T = 30.0 * np.arange(1, 200)


def _run(start, end, n=199):
    d = np.asarray(start, float) - end
    return {"sim": (end + d * np.exp(-T[:n] / 200.0)[:, None], T[:n], None)}


REFS = {k: np.where(np.arange(9) == i, 20.0, 0.0) for i, k in enumerate(design.SOURCES)}
ELSEWHERE = np.array([20.0, 20, 20, 0, 0, 0, 0, 0, 0])


def _study(**special):
    """Nine patterns in which every run returns, except those given."""
    runs = {f"pert2_{k}_{label}": _run(r + 5, r) for k, r in REFS.items()
            for label, _, _ in design.DISTURBANCES}
    runs.update(special)
    return analyze.analyse(runs, REFS, np.zeros((9, 2)), starts=analyze.study_starts())


def test_everything_returning():
    r = _study()
    assert (r["noise"]["returned"], r["noise"]["of"]) == (27, 27)
    assert r["noise"]["interval_95"][0] == pytest.approx(0.87, abs=0.005)      # as in the design
    assert r["erase_f100"]["chance"]["returns_needed"] == 4
    assert r["erase_f100"]["chance"]["p_at_least_observed"] < 1e-6
    assert r["often_against_once"]["fisher_p"] == 1.0
    assert r["left"] == {} and r["needs_extension"] == []


def test_the_size_of_each_change_is_carried_over():
    runs = {f"pert2_{k}_ctrl": _run(r + 5, r) for k, r in REFS.items()}
    size = dict(kind="ctrl", parameter=None, anion_max_relative_change=0.0)      # as make_configs.py writes it
    r = analyze.analyse(runs, REFS, np.zeros((9, 2)), changes={"A": {"runs": {"pert2_A_ctrl": size}}})
    assert r["runs"]["pert2_A_ctrl"]["anion_max_relative_change"] == 0.0
    assert r["runs"]["pert2_A_ctrl"]["kind"] == "ctrl"


def test_a_perfect_split_and_the_naming_of_new_patterns():
    once = ("new2", "new4", "new5", "new7")
    r = _study(**{f"pert2_{k}_erase_f100": _run(REFS[k], ELSEWHERE) for k in once})
    assert r["often_against_once"]["returned_and_not"] == [[4, 0], [0, 4]]
    assert r["often_against_once"]["fisher_p"] == pytest.approx(0.029, abs=5e-4)
    assert set(r["left"].values()) == {"new8"}
    r = _study(pert2_A_erase_f50=_run(REFS["A"], REFS["B"]),
               pert2_A_erase_f100=_run(REFS["A"], np.full(9, 7.0)))
    assert r["left"] == {"pert2_A_erase_f50": "B", "pert2_A_erase_f100": "uniform"}


def test_a_pattern_whose_control_left_is_not_interpreted():
    r = _study(pert2_new3_ctrl=_run(REFS["new3"], REFS["A"]))
    assert "new3" not in r["interpreted"]
    assert r["noise"]["of"] == 24 and r["erase_f100"]["of"] == 8
    assert r["runs"]["pert2_new3_erase_f50"]["outcome"] == "returned"          # still reported
    assert "new3" not in r["erase_f100"]["chance"]["patterns"]


def test_unsettled_cut_off_and_extended_runs():
    slow = {"sim": (REFS["A"] + np.linspace(3, 1.5, 199)[:, None], T, None)}
    r = _study(pert2_A_noise_s1p0_r1=slow, pert2_B_noise_s1p0_r1=_run(REFS["B"] + 5, REFS["B"], 60))
    assert r["needs_extension"] == ["pert2_A_noise_s1p0_r1"]
    assert r["incomplete"] == ["pert2_B_noise_s1p0_r1"]
    assert r["noise"]["of"] == 25
    r = _study(pert2_A_noise_s1p0_r1=slow,
               cont_pert2_A_noise_s1p0_r1=_run(REFS["A"] + 1.5, REFS["A"]))
    row = r["runs"]["pert2_A_noise_s1p0_r1"]
    assert (row["outcome"], row["extended"], r["needs_extension"]) == ("returned", True, [])
    # 1.5 exp(-t/200) falls below 1 at 81 s: the third sample of the extension.
    assert row["return_time_s"] == 6090.0
    r = _study(pert2_A_noise_s1p0_r1=slow, cont_pert2_A_noise_s1p0_r1=slow)
    assert r["runs"]["pert2_A_noise_s1p0_r1"]["outcome"] == "unresolved"
    assert r["needs_extension"] == [] and r["noise"]["of"] == 26


def test_a_stopped_run_is_settled_whatever_its_rounding():
    # November's pert_E_ctrl: published as settled from the full-precision
    # export, while no decay can be fitted to the trace rounded for the repository.
    v, t = analyze.load_packed(NOVEMBER / "pert_E_ctrl__sim.csv.gz")
    assert PUBLISHED["runs"]["pert_E_ctrl"]["settled"]
    assert not analyze.assess_steady_state(v, t, rate_tolerance=1e-4, drift_tolerance=0.1).settled
    assert analyze.settling(v, t)[0]
    # A slow, steady drift is under the rate limit but has not stopped.
    drift = REFS["A"] + 1e-5 * T[:, None]
    assert not analyze.settling(drift, T)[0]


def test_november_settling_is_unchanged_otherwise():
    for n, want in PUBLISHED["runs"].items():
        v, t = analyze.load_packed(NOVEMBER / f"{n}__sim.csv.gz")
        assert analyze.settling(v, t)[0] == want["settled"], n


def test_committed_results_match_the_packed_traces():
    folder = ROOT / "data" / "raw" / "betse_grn_2026-12_perturbation"
    runs = {**analyze.find_runs(folder, "pert2_", packed=True),
            **analyze.find_runs(folder, "cont_pert2_", packed=True)}
    got = analyze.analyse(runs, analyze.study_references(), analyze.load_xy(folder),
                          starts=analyze.study_starts())
    want = json.loads((STUDY / "results.json").read_text(encoding="utf-8"))
    for key in ("outcome", "state", "return_time_s"):
        assert {n: r.get(key) for n, r in got["runs"].items()} == {
            n: r.get(key) for n, r in want["runs"].items()}
    assert [(got[k]["returned"], got[k]["of"]) for k in ("noise", "erase_f50", "erase_f100")] == [
        (26, 27), (9, 9), (5, 8)]
    assert got["left"] == want["left"] == {
        "pert2_new1_erase_f100": "new4", "pert2_new2_erase_f100": "new6",
        "pert2_new5_erase_f100": "A", "pert2_new5_noise_s1p0_r1": "A"}
    assert got["erase_f100"]["chance"]["p_at_least_observed"] == pytest.approx(0.0002, abs=5e-5)
    assert got["erase_f100"]["chance"]["p_with_shares_at_upper_limit"] == pytest.approx(0.044, abs=5e-4)


def test_different_cells_are_refused():
    v, t, _ = _run(REFS["A"], REFS["A"])["sim"]
    with pytest.raises(ValueError, match="cells differ"):
        _study(pert2_A_ctrl={"sim": (v, t, np.ones((9, 2)))})
