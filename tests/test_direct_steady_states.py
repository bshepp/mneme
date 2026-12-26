"""The direct solver of studies/direct_steady_states against known answers."""
import sys
from pathlib import Path

import numpy as np
import pytest

STUDY = Path(__file__).resolve().parents[1] / "studies" / "direct_steady_states"
sys.path.insert(0, str(STUDY))
import solver  # noqa: E402

MV = 1e3


@pytest.fixture(scope="module")
def tissue():
    return solver.Tissue()


def random_state(t, seed):
    rng = np.random.default_rng(seed)
    c = np.exp(rng.normal(0, 0.8, t.n))
    y = solver.rest(t, c)
    y[:t.n] += rng.normal(0, 2e-3, t.n)
    y[2 * t.n:] = rng.uniform(0.3, 0.95, t.m)
    return y


@pytest.mark.parametrize("lead", [0.0, 0.01])
def test_jacobian_matches_finite_differences(lead):
    """Check c of the design, on a state far from rest."""
    tissue = solver.Tissue(lead=lead)
    y = random_state(tissue, 0)
    J = solver.jacobian(tissue, y).toarray()
    rng = np.random.default_rng(1)
    scale = np.r_[np.full(tissue.n, 1e-7), np.full(tissue.n, 1e-5), np.full(tissue.m, 1e-5)]
    for _ in range(20):
        d = scale * rng.standard_normal(tissue.size)
        numeric = (solver.rhs(tissue, y + d) - solver.rhs(tissue, y - d)) / 2
        exact = J @ d
        for part in solver.split(tissue, np.arange(tissue.size)):
            assert np.abs(numeric - exact)[part].max() < 1e-5 * np.abs(exact[part]).max()


def test_march_rests_where_its_own_equations_do():
    """With lead = dt the steady state is a fixed point of BETSE's step, to rounding."""
    t = solver.Tissue(lead=0.01)
    assert t.dt == 0.01
    plain = solver.Tissue()
    y = solver.integrate(t, solver.begin(t, np.random.default_rng(7).uniform(0, 1, t.n)), 3e4)
    y = solver.newton(t, y[t.n:2 * t.n])
    assert np.abs(solver.march(t, y, 100) - y)[:t.n].max() * MV < 1e-9
    shift = solver.newton(plain, y[t.n:2 * t.n]) - y
    assert 1e-3 < np.abs(shift[:t.n]).max() * MV < 0.1


def test_reduced_jacobian_matches_finite_differences(tissue):
    c = np.exp(np.random.default_rng(2).normal(0, 0.5, tissue.n))
    _, _, J = solver.reduced(tissue, c)
    d = 1e-6 * np.random.default_rng(3).standard_normal(tissue.n)
    numeric = (solver.reduced(tissue, c + d)[1] - solver.reduced(tissue, c - d)[1]) / 2
    assert np.abs(numeric - J @ d).max() < 1e-5 * np.abs(J @ d).max()


def test_flux_has_its_known_limits(tissue):
    """Plain diffusion without a voltage difference; no flux at Boltzmann balance."""
    t = tissue
    rng = np.random.default_rng(4)
    c = rng.uniform(0.5, 2, t.n)
    g = np.ones(t.m)
    level = np.concatenate([np.full(t.n, -0.05), c, g])
    expected = t.production - t.decay * c + t.into @ (t.rate * (c[t.j] - c[t.i]))
    assert np.allclose(solver.rhs(t, level)[t.n:2 * t.n], expected, rtol=1e-12, atol=1e-15)
    v = rng.normal(-0.05, 0.005, t.n)
    balanced = np.concatenate([v, np.exp(-t.kappa * v), g])
    turnover = t.production - t.decay * balanced[t.n:2 * t.n]
    flux = solver.rhs(t, balanced)[t.n:2 * t.n] - turnover
    assert np.abs(flux).max() < 1e-12 * balanced[t.n:2 * t.n].max()


def test_junctions_only_move_anion(tissue):
    y = random_state(tissue, 5)
    dc = solver.rhs(tissue, y)[tissue.n:2 * tissue.n]
    c = y[tissue.n:2 * tissue.n]
    assert tissue.mean_anion(dc) == pytest.approx(
        tissue.production - tissue.decay * tissue.mean_anion(c), abs=1e-14)


def test_without_gating_there_is_one_uniform_state():
    """Check a of the design: the K+ leak no longer sees the Anion."""
    t = solver.Tissue(K_half=1e30)
    expected = ((t.G_K * t.E_K + t.G_L * t.E_L) / (t.G_K + t.G_L)).mean()
    for seed in range(5):
        c = np.exp(np.random.default_rng(seed).normal(0, 1, t.n))
        v, c, _ = solver.split(t, solver.newton(t, c))
        assert np.abs(v - expected).max() * MV < 1e-6
        assert np.abs(c - 1).max() < 1e-9
    y = solver.integrate(t, solver.begin(t, np.random.default_rng(9).uniform(0, 2, t.n)), 5000.0)
    assert np.abs(y[t.n:2 * t.n] - 1).max() < 1e-3


def test_uniform_state_is_steady_and_unstable(tissue):
    """Check b of the design: -37.18 mV in studies/multistability."""
    y = solver.rest(tissue, np.ones(tissue.n))
    assert np.abs(y[:tissue.n] * MV + 37.18).max() < 0.005
    assert np.abs(solver.rhs(tissue, y)).max() < 1e-10
    assert solver.eigenvalues(tissue, y)[0].real > 1e-3


def test_march_and_integrator_agree(tissue):
    """Two independent codings of the same equations, over 3 s."""
    c = np.exp(np.random.default_rng(6).normal(0, 0.5, tissue.n))
    start = solver.begin(tissue, c)
    stepped = solver.march(tissue, start, 300)
    fine = solver.march(tissue, start, 0)
    assert np.array_equal(fine, start)
    smooth = solver.integrate(tissue, start, 3.0, rtol=1e-8)
    assert np.abs(stepped - smooth)[:tissue.n].max() * MV < 0.05
    assert np.abs(stepped - smooth)[tissue.n:2 * tissue.n].max() < 0.01


def test_integrate_keeps_no_steps_and_ends_where_solve_ivp_does(tissue):
    """Without sample times the steps are taken one by one and dropped; the end is solve_ivp's, bit for bit."""
    from scipy.integrate import solve_ivp

    start = random_state(tissue, 8)
    atol = np.r_[np.full(tissue.n, 1e-8), np.full(tissue.n, 1e-7), np.full(tissue.m, 1e-7)]
    kept = solve_ivp(lambda _, x: solver.rhs(tissue, x), (0.0, 400.0), start, method="BDF", rtol=1e-6, atol=atol,
                     jac=lambda _, x: solver.jacobian(tissue, x))
    assert kept.success and kept.y.shape[1] > 50
    assert np.array_equal(solver.integrate(tissue, start, 400.0), kept.y[:, -1])
    sampled = solver.integrate(tissue, start, 400.0, t_eval=[200.0, 400.0])
    assert sampled.shape == (2, len(start))
    assert np.abs(sampled[-1] - kept.y[:, -1]).max() < 1e-12
    # follow reports the extremes of each cell's voltage over those same steps
    end, low, high = solver.follow(tissue, start, 400.0)
    assert np.array_equal(end, kept.y[:, -1])
    assert np.array_equal(low, kept.y[:tissue.n].min(axis=1)) and np.array_equal(high, kept.y[:tissue.n].max(axis=1))


def test_first_step_can_carry_what_betse_carries(tissue):
    """With `seen`, the leak of the first step uses that Anion field; later steps do not."""
    t = tissue
    rng = np.random.default_rng(10)
    y = random_state(t, 10)
    v, c, _ = solver.split(t, y)
    old = c * np.exp(rng.normal(0, 0.5, t.n))
    assert np.array_equal(solver.march(t, y, 5, seen=c), solver.march(t, y, 5))
    plain, carried = solver.march(t, y, 1), solver.march(t, y, 1, seen=old)
    shift = -t.dt / t.cm * t.G_K * (1 / (1 + old / t.K_half) - 1 / (1 + c / t.K_half)) * (v - t.E_K)
    assert np.allclose(carried[:t.n] - plain[:t.n], shift, rtol=1e-9, atol=1e-18)
    assert np.array_equal(carried[t.n:], plain[t.n:])
    # Carrying on needs the voltage differences the last step left: those of the state before it.
    assert np.array_equal(solver.march(t, carried, 4, dv=v[t.j] - v[t.i]), solver.march(t, y, 5, seen=old))


def test_image_lookup_is_exact_for_a_linear_image(tissue):
    """Bilinear lookup and smoothing leave a linear ramp unchanged inside the grid."""
    ramp = np.tile(np.linspace(0, 255, 500), (500, 1))
    c = solver.anion_from_image(tissue, ramp)
    x0, x1 = tissue.extent[:2]
    grid_x = np.linspace(x0, x1, tissue.grid[1])
    at = (tissue.centres[:, 0] - x0) / (x1 - x0)
    assert np.abs(c - at).max() < 1.0 * (grid_x[1] - grid_x[0]) / (x1 - x0)


DATA = STUDY.parents[1] / "data" / "raw" / "betse_grn_2026-12"


def packed(run):
    return np.loadtxt(DATA / f"{run}.csv.gz", delimiter=",", skiprows=1)[:, 2:]


@pytest.mark.parametrize("length, seed", [(100, 4), (25, 10)])
def test_random_start_follows_betse_to_the_same_pattern(tissue, length, seed):
    """Checks f and g of the design, from the committed traces alone."""
    from checks import random_red

    trace = packed(f"basin2_L{length}_r{seed:02d}__init")
    start = solver.begin(tissue, solver.anion_from_image(tissue, random_red(length, seed)))
    first = solver.integrate(tissue, start, 30.01, rtol=1e-8)
    assert np.abs(first[:tissue.n] * MV - trace[0]).max() < 0.02
    state, slowest, _ = solver.settle(tissue, start)
    assert slowest.real < 0
    assert np.abs(state[:tissue.n] * MV - trace[-1]).max() < 0.1


def test_settle_does_not_stop_at_an_unstable_state(tissue):
    """From next to the uniform state the run goes on and ends in a pattern."""
    c = 1 + 1e-6 * np.random.default_rng(8).standard_normal(tissue.n)
    start = solver.rest(tissue, c)
    assert np.abs(solver.newton(tissue, c)[tissue.n:2 * tissue.n] - 1).max() < 1e-6
    state, slowest, _ = solver.settle(tissue, start)
    assert slowest.real < 0
    assert np.ptp(state[:tissue.n]) * MV > 10


def test_march_reproduces_betse_between_samples(tissue):
    """Check e in miniature: BETSE's own first sample, by BETSE's own steps."""
    from checks import random_red

    trace = packed("basin2_L25_r01__init")
    y = solver.begin(tissue, solver.anion_from_image(tissue, random_red(25, 1)))
    y = solver.march(tissue, y, 3001)
    assert np.abs(y[:tissue.n] * MV - trace[0]).max() < 1e-4
    for sample in trace[1:6]:
        y = solver.march(tissue, y, 3000)
        assert np.abs(y[:tissue.n] * MV - sample).max() < 1e-4


def test_committed_checks_passed():
    import json

    summary = json.loads((STUDY / "checks.json").read_text(encoding="utf-8"))["summary"]
    assert summary["runs"] == 77
    assert all(summary[k]["passed"] for k in "defgh")
