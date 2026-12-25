"""The disturbances and counting rules of studies/perturbation_direct."""
import importlib.util
import itertools
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import binom, mannwhitneyu, rankdata, spearmanr

STUDY = Path(__file__).resolve().parents[1] / "studies" / "perturbation_direct"


def by_path(name):
    """Load a script of the study under its own name: other studies have an analyze.py too."""
    spec = importlib.util.spec_from_file_location(f"perturbation_direct_{name}", STUDY / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


design = by_path("design")
an = by_path("analyze")
run = by_path("run")
sys.path.insert(0, str(STUDY.parent))
from perturbation_second_tissue.design import disturb as december  # noqa: E402


# ---- the disturbances (check c of the design) ----

@pytest.fixture(scope="module")
def field():
    rng = np.random.default_rng(0)
    depol = rng.random(246) < 0.45
    return np.where(depol, rng.uniform(1.5, 2.5, 246), rng.uniform(0.1, 0.4, 246)), depol


def test_run_list():
    labels = design.labels()
    assert len(labels) == len(set(labels)) == 166
    assert len(design.port_checked()) == 14
    assert len(design.single_runs()) == 6 and design.clean_runs()[0] == "ctrl@clean"
    assert Counter(map(design.condition, labels)) == {
        "ctrl": 1, "erase_depol_f50": 1, "noise_s0p5": 10, "noise_s1p0": 10, "noise_s1p5": 10,
        "noise_s2p0": 10, **{f"erase_{h}{x}": n for h in ("depol", "pol")
                             for x, n in (("", 1), ("_open", 1), ("_shuffle", 30), ("_scatter", 30))}}


def test_the_december_disturbances_are_unchanged(field):
    c, depol = field
    for label, kind, par in (("ctrl", "ctrl", None), ("noise_s0p5_r1", "noise", (0.5, 1)),
                             ("noise_s1p0_r2", "noise", (1.0, 2)), ("erase_depol_f50", "erase", 0.5),
                             ("erase_depol", "erase", 1.0)):
        out, opened = design.disturbed(c, depol, label)
        assert np.array_equal(out, december(c, depol, kind, par)) and not opened
    assert np.array_equal(design.disturbed(c, depol, "noise_s2p0_r7")[0],
                          december(c, depol, "noise", (2.0, 7)))


@pytest.mark.parametrize("half", ["depol", "pol"])
def test_erasure_ladder(field, half):
    c, depol = field
    erased = depol if half == "depol" else ~depol
    plain, opened = design.disturbed(c, depol, f"erase_{half}")
    assert not opened
    assert np.array_equal(plain[~erased], c[~erased])               # the other region is untouched
    assert np.allclose(plain[erased], c[~erased].mean(), rtol=1e-12)
    wide, opened = design.disturbed(c, depol, f"erase_{half}_open")
    assert opened and np.array_equal(wide, plain)

    shuffled, opened = design.disturbed(c, depol, f"erase_{half}_shuffle_r3")
    assert opened
    assert np.array_equal(shuffled[erased], plain[erased])          # the erased cells stay level
    assert np.array_equal(np.sort(shuffled[~erased]), np.sort(c[~erased]))
    assert (shuffled[~erased] != c[~erased]).mean() > 0.9

    scattered, opened = design.disturbed(c, depol, f"erase_{half}_scatter_r3")
    assert opened
    assert np.array_equal(np.sort(scattered), np.sort(plain))       # the same 246 values
    assert (scattered[~erased] != plain[~erased]).mean() > 0.5      # the outline is gone
    again = design.disturbed(c, depol, f"erase_{half}_scatter_r3")[0]
    other = design.disturbed(c, depol, f"erase_{half}_scatter_r4")[0]
    assert np.array_equal(scattered, again) and not np.array_equal(scattered, other)


def test_input_is_left_alone_and_unknown_labels_fail(field):
    c, depol = field
    before = c.copy()
    for label in design.labels():
        design.disturbed(c, depol, label)
    assert np.array_equal(c, before)
    for label in ("erase_all", "noise", "erase_depol_mix_r1", "shake"):
        with pytest.raises((ValueError, IndexError)):
            design.disturbed(c, depol, label)


# ---- the statistics ----

def test_rank_sum_exact():
    rng = np.random.default_rng(1)
    a, b = rng.normal(0, 1, 7), rng.normal(0.8, 1, 9)
    assert an.rank_sum_exact(a, b) == pytest.approx(mannwhitneyu(a, b, method="exact").pvalue, rel=1e-9)
    a, b = np.array([1, 1, 2, 8, 8.0]), np.array([1, 2, 2, 3, 3, 8.0])      # with ties: by enumeration
    ranks = rankdata(np.concatenate([a, b]))
    sums = [ranks[list(pick)].sum() for pick in itertools.combinations(range(11), 5)]
    centre = 5 * ranks.sum() / 11
    brute = np.mean(np.abs(np.array(sums) - centre) >= abs(ranks[:5].sum() - centre) - 1e-9)
    assert an.rank_sum_exact(a, b) == pytest.approx(brute, rel=1e-9)


def test_other_statistics():
    assert an.at_least(3, [0.2] * 9) == pytest.approx(binom.sf(2, 9, 0.2), rel=1e-12)
    assert an.at_least(0, [0.3, 0.1]) == pytest.approx(1)
    assert an.at_least(2, [0.0, 0.0, 0.0]) == 0
    assert an.holm([0.01, 0.04]) == [0.02, 0.04]
    assert an.holm([0.03, 0.02]) == [0.04, 0.04]
    assert an.holm([0.04, None]) == [0.04, None]
    rng = np.random.default_rng(2)
    x = rng.normal(size=24)
    y = 0.6 * x + rng.normal(size=24)
    rho, p, p_scipy = an.spearman(x, y, draws=50000)
    assert rho == pytest.approx(spearmanr(x, y).statistic, abs=1e-12)
    assert p == pytest.approx(p_scipy, rel=0.35)
    low, high = an.bootstrap(np.array([1.0] * 10 + [0.0] * 10))
    assert 0.25 < low < 0.5 < high < 0.75


# ---- the counting rules, on made-up runs ----

def made_up(rule, n=12):
    """Runs of n patterns whose outcome is rule(k, label): 'own', another pattern's number,
    'new', 'uniform', 'unresolved' or 'failed'."""
    rng = np.random.default_rng(3)
    names = list(an.KNOWN_NINE) + [f"new{k}" for k in range(8, 8 + n - 9)]
    pattern_v = rng.normal(-48, 8, (n, 246))
    extra = {"new": rng.normal(-48, 8, 246), "uniform": np.full(246, -37.2)}
    states = np.vstack([pattern_v, extra["new"], extra["uniform"]])
    labels = design.labels() + design.clean_runs()
    rows = [(k, x, rule(k, label)) for k in range(n) for x, label in enumerate(labels)]
    state = [k if o == "own" else n if o == "new" else n + 1 if o == "uniform" else -1 if isinstance(o, str) else o
             for k, _, o in rows]
    return dict(labels=np.array(labels), pattern_names=np.array(names), pattern_v=pattern_v,
                pattern_starts=np.arange(100, 100 + 10 * n, 10)[::-1], states_v=states,
                run_pattern=np.array([r[0] for r in rows]), run_label=np.array([r[1] for r in rows]),
                state=np.array(state), failed=np.array([r[2] == "failed" for r in rows]),
                port_gap=np.where(np.arange(len(rows)) % 50 == 0, 0.05, np.nan),
                displaced_30s=np.full(len(rows), 12.0))


def rule(k, label):
    seed = int(label.rpartition("_r")[2]) if "_r" in label else 0
    if label == "ctrl":
        return "failed" if k == 11 else "own"
    if label.startswith("noise"):
        return "own" if not label.startswith("noise_s2p0") or seed <= k else (k + 1) % 12
    if label.startswith("erase_pol"):
        return {"erase_pol": "uniform", "erase_pol_open": "new"}.get(label, (k + 1) % 12)
    if label == "erase_depol_f50":
        return "unresolved" if k == 3 else "own"
    if k > 5 or "scatter" in label:
        return (k + 2) % 12
    return "own" if "shuffle" not in label or seed <= 15 else (k + 2) % 12


def rule_with_clean(k, label):
    """The clean starts end as the study's own runs do, but for one."""
    if not label.endswith("@clean"):
        return rule(k, label)
    base = label.removesuffix("@clean")
    return (k + 3) % 12 if (k, base) == (2, "erase_depol") else rule(k, base)


def test_counting_rules():
    r = an.analyse(made_up(rule_with_clean))
    assert r["clean_starts"] == dict(runs=72, different=[
        dict(pattern="new1", label="erase_depol", as_betse="returned", at_once="new4")])
    assert r["runs"] == 12 * 166 and r["control_failed"] == ["new10"]
    assert r["left_out"]["failed"] == 1 and r["left_out"]["unresolved"] == 1
    assert r["outcomes"]["uniform"] == 12 and r["outcomes"]["new pattern"] == 12
    assert r["destinations"]["A"]["erase_pol_open"] == "new32"
    assert r["destinations"]["A"]["erase_pol"] == "uniform"
    assert r["destinations"]["new2"]["erase_depol_f50"] == "unresolved"
    assert r["half_erasure"] == dict(returned=10, counted=10)

    q1 = r["question_1"]["by_strength"]
    assert q1["0.5"]["share"] == 1 and q1["0.5"]["patterns_all_returned"] == 11
    assert (q1["2.0"]["returned"], q1["2.0"]["counted"]) == (55, 110)
    assert r["question_1"]["december_fields"] == dict(returned=27, counted=27)

    q2 = r["question_2"]
    assert (q2["returned"], q2["counted"], q2["chance_expected"], q2["p"]) == (6, 11, 0, 0)
    upper = an.interval(0, 30)[1]
    assert q2["p_upper"] == pytest.approx(binom.sf(5, 11, upper), rel=1e-9)

    q4 = r["question_4"]
    assert q4["testable"] and q4["patterns"] == 11
    assert list(q4["mean_return_share"].values()) == pytest.approx([6 / 11, 6 / 11, 3 / 11, 0])
    assert [q4["steps"][s]["holds_part"] for s in an.STEPS] == [False, True, True]
    assert q4["steps"]["junctions"]["interval"] == [0, 0]

    q5 = r["question_5"]
    assert q5["erasure"]["returned"] == 0 and not q5["ladder"]["testable"]
    assert not r["question_3"]["new"]["erasure"]["testable"]            # two new patterns only
    assert r["integrator_check"]["different"] == 0


def test_often_reached_finds_a_built_in_link():
    names = np.array(list(an.KNOWN_NINE) + [f"new{k}" for k in range(8, 32)])
    starts = np.r_[np.full(9, 500.0), np.arange(24, 0, -1.0)]
    erased = np.r_[np.zeros(9), (np.arange(24) < 10).astype(float)]     # the ten most often reached return
    noise_share = np.r_[np.zeros(9), np.linspace(1, 0.2, 24)]
    use = np.ones(33, dtype=bool)
    new = an.often_reached(names, starts, erased, noise_share, use, True)
    assert new["patterns"] == 24 and new["erasure"]["returned"] == 10
    assert new["erasure"]["p"] == pytest.approx(mannwhitneyu(starts[9:19], starts[19:], method="exact").pvalue)
    assert new["noise"]["rho"] == pytest.approx(1) and new["noise"]["holm"] < 0.001
    everything = an.often_reached(names, starts, erased, noise_share, use, False)
    assert everything["patterns"] == 33 and everything["noise"]["rho"] < 0.5
    flat = an.often_reached(names, starts, erased, np.ones(33), use, True)
    assert not flat["noise"]["testable"] and flat["erasure"]["holm"] == flat["erasure"]["p"]


# ---- the committed runs ----

def same(a, b):
    """Equal, with numbers compared to nine digits: platforms differ in the last ones."""
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    if isinstance(a, float) or isinstance(b, float):
        return a == pytest.approx(b, rel=1e-9, abs=1e-12)
    return a == b


def drawn(result):
    """Take out the numbers that rest on random reorderings or resamples: (p values, interval ends)."""
    ps, ends = [], []
    for group in result["question_3"].values():
        ps += [group["noise"].pop("p"), group["noise"].pop("holm"), group["erasure"].pop("holm")]
    for ladder in (result["question_4"], result["question_5"]["ladder"]):
        for step in ladder["steps"].values():
            ends += step.pop("interval")
            step.pop("holds_part")
    return ps, ends


def test_committed_runs_give_the_committed_results():
    data = an.load(STUDY / "runs.npz")
    assert len(data["state"]) == 33 * 172 and not data["failed"].any() and (data["state"] >= 0).all()
    assert [str(x) for x in data["labels"]] == design.labels() + design.clean_runs()
    fresh = json.loads(json.dumps(an.analyse(data)))
    committed = json.loads((STUDY / "results.json").read_text(encoding="utf-8"))
    (p_fresh, ends_fresh), (p_committed, ends_committed) = drawn(fresh), drawn(committed)
    assert same(fresh, committed)
    assert p_fresh == pytest.approx(p_committed, rel=0.5)          # another numpy may draw differently
    assert ends_fresh == pytest.approx(ends_committed, abs=0.03)
    assert fresh["runs"] == 5478 and fresh["question_2"]["returned"] == 14
    assert fresh["integrator_check"] == dict(runs=462, different=1, interval=an.interval(1, 462))


def test_recheck_with_betse_steps():
    """The numbers quoted from the recheck: 67 of 70 end alike, and all seven patterns still lose runs."""
    sys.modules["analyze"] = an         # explore.py imports the study's analyze by its plain name
    try:
        explore = by_path("explore")
    finally:
        del sys.modules["analyze"]
    r = explore.rechecked(an.load(STUDY / "runs.npz"), an.load(STUDY / "recheck.npz"))
    assert (r["runs"], r["same_end"], r["unresolved"]) == (70, 67, 0)
    assert (r["returned_integrator"], r["returned_betse_steps"]) == (49, 52)
    assert len(r["patterns"]) == 7 and all(p["returned_betse_steps"] < 10 for p in r["patterns"].values())
    assert r["largest_shift_of_a_resting_state_mV"] < 0.25
    looks = explore.explore(an.load(STUDY / "runs.npz"))
    assert [(x["name"], x["runs"]) for x in looks["patterns_outside_the_33"]] == [("new32", 2), ("new33", 5)]
    assert looks["halves"]["depol_only"] == 11 and looks["halves"]["pol_only"] == 2


# ---- the solver on this study's runs ----

def test_patterns_are_the_33_steady_states():
    t, known = run.shared()
    assert [p["name"] for p in known[:4]] == ["A", "new7", "new4", "new6"]
    assert len(known) == 33 and sum(p["starts"] for p in known) == 2000
    for p in known[::8]:
        assert np.abs(run.solver.rhs(t, p["y"])).max() < 1e-10
        assert 100 < p["depol"].sum() < 135


def test_two_december_outcomes_from_committed_files():
    """Check a in miniature: BETSE saw new5 fall into A under this noise field, and A regrow."""
    t, known = run.shared()
    index = {p["name"]: k for k, p in enumerate(known)}
    fell = run.follow(index["new5"], "noise_s1p0_r1", False)
    assert np.abs(fell["v"] - known[index["A"]]["y"][:t.n] * 1e3).max() < 0.01
    back = run.follow(index["A"], "erase_depol", False)
    assert np.abs(back["v"] - known[index["A"]]["y"][:t.n] * 1e3).max() < 0.01
    assert 15 < back["displaced_30s"] < 25


def test_committed_checks_passed():
    a = json.loads((STUDY / "check_a.json").read_text(encoding="utf-8"))
    assert a["runs"] == 53 and a["same"] >= 52 and a["passed"]
    b = json.loads((STUDY / "check_b.json").read_text(encoding="utf-8"))
    assert b["passed"]
    for label in ("erase_pol", "noise_s2p0_r1", "erase_depol_scatter_r1"):
        assert b[label]["samples"] == 199 and b[label]["worst_mV"] <= 0.01
        assert b[label]["change_at_once"]["first_sample_mV"] > 0.01     # why the first form failed
        assert b[label]["change_at_once"]["last_sample_mV"] < 0.01      # and still the same end
