"""The second-tissue basin analysis against known answers.

The November basin runs were analysed by a different script
(studies/basins/analyze.py). Its published outcome is the known answer here.
"""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT / "studies" / "basins_second_tissue"
NOVEMBER = ROOT / "data" / "raw" / "betse_grn_2026-11"


def _load(name):
    spec = importlib.util.spec_from_file_location(f"basins2_{name}", STUDY / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


analyze = _load("analyze")
make_queue = _load("make_queue")


@pytest.fixture(scope="module")
def november():
    refs = {k: analyze.load_packed(NOVEMBER / f"settle_{k}__sim.csv.gz")[0][-1] for k in "AB"}
    runs = analyze.find_runs(NOVEMBER, "basin_", packed=True)
    return analyze.analyse(runs, refs, analyze.load_xy(NOVEMBER))


def test_november_outcome_is_reproduced(november):
    rows = november["runs"]
    assert {n: r.get("state") for n, r in rows.items()} == {
        "basin_L25_r1": "A", "basin_L25_r2": "A", "basin_L25_r3": None, "basin_L25_r4": None,
        "basin_L100_r1": "new1", "basin_L100_r2": "new2", "basin_L100_r3": "B",
        "basin_L100_r4": "new3"}
    assert november["counts"] == {"settled": 6, "unsettled": 2, "incomplete": 0}
    assert november["n_patterns_reached"] == 5
    assert november["n_patterns_not_A_or_B"] == 3
    # 24.6 mV is the smallest distance between any two in studies/basins/RESULTS.md.
    assert november["smallest_between_mV"] == pytest.approx(24.64, abs=0.01)


def test_november_fine_against_coarse(november):
    assert november["by_length"][25]["n_not_A_or_B"] == 0
    assert november["by_length"][25]["n_settled"] == 2
    assert november["by_length"][100]["n_not_A_or_B"] == 3
    # 0 of 2 against 3 of 4: C(4,3) * C(2,0) / C(6,3) = 0.2 in each tail that counts.
    assert november["fisher_p"] == pytest.approx(0.4)
    # Four of the six settled starts are the only one to reach their pattern.
    assert november["chance_next_start_is_unseen"] == pytest.approx(4 / 6)


def test_committed_results_match_the_packed_traces():
    december = ROOT / "data" / "raw" / "betse_grn_2026-12"
    refs = {k: analyze.load_packed(analyze.SEPTEMBER / f"{f}.csv.gz")[0][-1]
            for k, f in analyze.REFERENCES.items()}
    got = analyze.analyse(analyze.find_runs(december, "basin2_", packed=True), refs,
                          analyze.load_xy(december))
    want = json.loads((STUDY / "results.json").read_text(encoding="utf-8"))
    assert got["counts"] == want["counts"] == {"settled": 24, "unsettled": 0, "incomplete": 0}
    assert {n: r["state"] for n, r in got["runs"].items()} == {
        n: r["state"] for n, r in want["runs"].items()}
    assert got["fisher_p"] == pytest.approx(want["fisher_p"])
    assert got["smallest_between_mV"] == pytest.approx(want["smallest_between_mV"], abs=1e-3)


def _settled(end, n=199):
    t = 30.0 * np.arange(1, n + 1)
    return end + 5.0 * np.exp(-t / 200.0)[:, None], t, None


def test_incomplete_run_is_not_counted_and_extension_is_used():
    xy = np.zeros((4, 2))
    refs = {"A": np.array([0.0, 0, 20, 20]), "B": np.array([20.0, 20, 0, 0])}
    slow = refs["B"] + np.linspace(3, 1.5, 199)[:, None]
    runs = {
        "basin2_L25_r01": {"init": _settled(refs["A"])},
        "basin2_L25_r02": {"init": _settled(refs["A"], n=50)},
        "basin2_L100_r01": {"init": (slow, 30.0 * np.arange(1, 200), None),
                            "sim": _settled(refs["B"])},
        "basin2_L100_r02": {"init": (slow, 30.0 * np.arange(1, 200), None)},
        "basin2_L100_r03": {"init": _settled(np.full(4, 7.0))},
    }
    r = analyze.analyse(runs, refs, xy)
    assert [row["status"] for row in r["runs"].values()] == [
        "settled", "incomplete", "settled", "unsettled", "settled"]
    assert r["runs"]["basin2_L100_r01"]["state"] == "B"
    assert r["runs"]["basin2_L100_r03"]["state"] == "uniform"
    assert r["n_patterns_reached"] == 2


def test_different_cells_are_refused():
    refs = {"A": np.zeros(4), "B": np.full(4, 9.0)}
    v, t, _ = _settled(refs["A"])
    with pytest.raises(ValueError, match="cells differ"):
        analyze.analyse({"basin2_L25_r01": {"init": (v, t, np.ones((4, 2)))}}, refs, np.zeros((4, 2)))


def test_interval_matches_published_values():
    # Exact 95 % intervals: 0 of 10 gives 1 - 0.025**(1/10); 5 of 10 is a table value.
    assert analyze.interval(0, 10) == pytest.approx([0.0, 1 - 0.025 ** 0.1])
    assert analyze.interval(5, 10) == pytest.approx([0.1871, 0.8129], abs=1e-4)


def test_queue_skips_finished_runs_and_requeues_cut_off_ones(tmp_path):
    (tmp_path / "logs").mkdir()
    (tmp_path / "basin2_runs.txt").write_text("done\ncut\nfresh\n")
    for run, n in (("done", 199), ("cut", 12)):
        d = tmp_path / "RESULTS" / run / "init" / "Vmem2D_TextExport"
        d.mkdir(parents=True)
        for i in range(n):
            (d / f"Vmem2D_{i}.csv").touch()
        (tmp_path / "logs" / f"{run}.out").touch()
    make_queue.main([str(tmp_path)])
    assert (tmp_path / "queue.txt").read_text() == "cut|init,plot init|1\nfresh|init,plot init|1\n"
    assert (tmp_path / "logs" / "done.out").exists()
    assert not (tmp_path / "logs" / "cut.out").exists()


def test_queue_takes_another_run_list(tmp_path):
    (tmp_path / "logs").mkdir()
    (tmp_path / "pert2_runs.txt").write_text("pert2_A_ctrl\n")
    make_queue.main([str(tmp_path), "--phase", "sim", "--list", "pert2_runs.txt"])
    assert (tmp_path / "queue.txt").read_text() == "pert2_A_ctrl|sim,plot sim|1\n"
