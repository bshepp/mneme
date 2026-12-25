"""The counting rules of studies/direct_steady_states on made-up starts."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

STUDY = Path(__file__).resolve().parents[1] / "studies" / "direct_steady_states"
# Loaded by path: other studies have an analyze.py too.
spec = importlib.util.spec_from_file_location("direct_steady_states_analyze", STUDY / "analyze.py")
an = importlib.util.module_from_spec(spec)
spec.loader.exec_module(an)


@pytest.fixture(scope="module")
def ref():
    return an.references()


def same(a, b):
    """Equal, with numbers compared to nine digits: platforms differ in the last ones."""
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    if isinstance(a, float) or isinstance(b, float):
        return a == pytest.approx(b, rel=1e-9, abs=1e-12)
    return a == b


def made_up(rows, length, port=None):
    n = len(rows)
    return dict(v_mV=np.array(rows, dtype=float), length=np.array(length), seed=np.arange(n),
                slowest=np.where(np.isnan(np.array(rows)[:, 0]), np.nan, -0.002),
                port_gap_mV=np.full(n, np.nan) if port is None else np.array(port, dtype=float))


def test_references_are_the_nine_known_patterns(ref):
    assert len(ref) == 9
    values = np.array(list(ref.values()))
    assert values.shape == (9, 246)
    d = an.pdist(values, "chebyshev")
    assert d.min() == pytest.approx(27.99, abs=0.05)


def test_counts_names_and_leaves_out(ref):
    rng = np.random.default_rng(0)
    strange = ref["A"][rng.permutation(246)]
    rows = [ref["A"]] * 5 + [ref["new6"] + 0.05] * 3 + [strange, np.full(246, -37.18), np.full(246, np.nan)]
    r = an.analyse(made_up(rows, [25] * 5 + [100] * 6, [0.05] * 4 + [30.0] + [np.nan] * 6), ref)
    assert (r["starts"], r["unresolved"], r["uniform"]) == (11, 1, 1)
    assert {x["pattern"]: x["starts"] for x in r["table"]} == {"A": 5, "new6": 3, "new8": 1}
    assert sum(x["share"] for x in r["table"]) == pytest.approx(1)
    assert r["question_3"]["patterns"] == 3
    assert r["question_3"]["unseen_share"] == pytest.approx(1 / 9)
    assert r["question_4"]["outside_decembers_eight"] == pytest.approx(1 / 9)
    assert r["integrator_check"]["different"] == 1
    assert r["question_5"]["outside_A_and_B"]["table"] == [[0, 5], [4, 0]]


def test_committed_starts_give_the_committed_results(ref):
    data = an.load(STUDY / "starts.npz")
    assert len(data["seed"]) == 2000 and data["v_mV"].shape == (2000, 246)
    assert sorted(data["seed"][data["length"] == 25]) == list(range(1001, 2001))
    assert sorted(data["seed"][data["length"] == 100]) == list(range(2001, 3001))
    fresh = json.loads(json.dumps(an.analyse(data, ref)))
    committed = json.loads((STUDY / "results.json").read_text(encoding="utf-8"))
    assert same(fresh, committed)
    assert fresh["question_3"]["patterns"] == 33


def test_threshold_rule():
    base = np.zeros(246)
    near, far = base.copy(), base.copy()
    near[3], far[7] = 0.9, 3.0
    v = np.array([base, near, far])
    assert [len(np.unique(an.group(v, x))) for x in an.THRESHOLDS_MV] == [3, 2, 1, 1]
    near[3] = 1.0           # the rule is "below"
    assert len(np.unique(an.group(np.array([base, near]), 1.0))) == 2


def test_estimates_match_the_december_numbers():
    december = np.array([7, 6, 4, 3, 1, 1, 1, 1])
    assert an.unseen_share(december) == pytest.approx(0.1667, abs=1e-4)
    assert an.richness(december) == pytest.approx(13.75)
    low, high = an.interval(7, 24)
    assert (round(low, 2), round(high, 2)) == (0.13, 0.51)
    assert an.interval(0, 200)[1] == pytest.approx(0.0183, abs=1e-4)


def test_draws_of_24_recover_a_known_case():
    """Twenty equally likely patterns: 24 draws see 20 (1 - 0.95^24) = 14.2 on average."""
    names = np.repeat([f"p{k:02d}" for k in range(20)], 100)
    length = np.tile([25, 100], 1000)
    r = an.how_24_do(names, length, draws=2000)
    assert 13 <= r["patterns_seen"][1] <= 15
    assert abs(r["unseen_actual"][1] - 0.95 ** 24) < 0.06
