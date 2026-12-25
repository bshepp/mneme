"""The equations of BETSE's fast solver for the gene-network tissue, solved directly.

Variables: voltage v (V) and Anion c (mmol/L) per cell, opening g per junction.
README.md gives the equations. Needs numpy, scipy and threadpoolctl (which
scikit-learn installs); the port is compiled with numba where that is
installed and gives the same numbers without it.
"""
from pathlib import Path

import numpy as np
from scipy.integrate import BDF, solve_ivp
from scipy.sparse import coo_matrix, csc_matrix
from threadpoolctl import ThreadpoolController

try:
    from numba import njit
except ImportError:
    def njit(f):
        return f

TISSUE = Path(__file__).with_name("tissue_september.npz")
RATES_PER_S = 1.0e3            # BETSE's junction rates are per ms
# These matrices are too small to share: on 20 threads the eigenvalues take 3
# times as long as on one, and far longer when two programs run at once.
one_thread = ThreadpoolController().wrap(limits=1, user_api="blas")


class Tissue:
    """The cells and constants. Keyword arguments replace a constant.

    lead: BETSE computes the Anion flux from concentrations to which this
    step's production and decay were already applied. Its resting states
    therefore solve the equations with c + dt * (production - decay * c) in
    the flux. lead=dt gives exactly those; the default 0 gives the equations
    themselves, whose states differ by about 0.05 mV.
    """

    def __init__(self, path=TISSUE, **changes):
        with np.load(path) as f:
            values = {k: f[k] for k in f.files}
        values["lead"] = 0.0
        values.update(changes)
        for k, x in values.items():
            x = np.asarray(x)
            setattr(self, k, x if x.ndim else x.item())
        self.n, self.m = len(self.volume), len(self.i)
        self.rate = self.D * self.area / self.length          # flux per unit concentration
        self.kappa = self.z / self.volts
        n, m, e = self.n, self.m, np.arange(self.m)
        # dv_j - dv_i for each junction
        self.diff = coo_matrix((np.r_[np.ones(m), -np.ones(m)], (np.r_[e, e], np.r_[self.j, self.i])),
                               shape=(m, n)).tocsr()
        # + into i, - into j, per volume
        self.into = coo_matrix((np.r_[1 / self.volume[self.i], -1 / self.volume[self.j]],
                                (np.r_[self.i, self.j], np.r_[e, e])), shape=(n, m)).tocsr()
        L = np.zeros((n, n))
        np.add.at(L, (self.i, self.j), 1.0)
        np.add.at(L, (self.j, self.i), 1.0)
        L[np.arange(n), np.arange(n)] = -L.sum(axis=1)
        self.coupling = self.G_gj[:, None] * L
        # The full Jacobian always has the same pattern; its entries are filled in jacobian().
        i, j, c, g = self.i, self.j, n, 2 * n
        d = np.arange(n)
        self._rows = np.r_[d, i, j, d, d,
                           d + c, i + c, i + c, j + c, j + c,
                           i + c, i + c, j + c, j + c, i + c, j + c,
                           e + g, e + g, e + g]
        self._cols = np.r_[d, j, i, d + c, d + c,
                           d + c, i + c, j + c, i + c, j + c,
                           i, j, i, j, e + g, e + g,
                           i, j, e + g]
        self.size = 2 * n + m

    def mean_anion(self, c):
        return float(self.volume @ c / self.volume.sum())


def bernoulli(a):
    """a / (1 - exp(-a)) and its derivative, smooth through 0."""
    a = np.asarray(a, dtype=float)
    small = np.abs(a) < 1e-3
    s = np.where(small, 1.0, a)
    q = -np.expm1(-s)
    value = np.where(small, 1 + a / 2 + a * a / 12, s / q)
    slope = np.where(small, 0.5 + a / 6 - a**3 / 180, (q - s * np.exp(-s)) / q**2)
    return value, slope


def gate_rates(t, dv):
    """Opening and closing rate of the junctions (1/s) and their derivatives in dv (1/s/V)."""
    mv = 1e3 * np.abs(dv)
    a = t.gj_lamb * np.exp(-t.gj_a1 * (mv - t.gj_vth))
    b0 = t.gj_lamb * np.exp(t.gj_a2 * (mv - t.gj_vth))
    b = b0 / (1 + 50 * b0)
    s = 1e3 * np.sign(dv)
    return (RATES_PER_S * a, RATES_PER_S * b, -RATES_PER_S * t.gj_a1 * a * s,
            RATES_PER_S * t.gj_a2 * b / (1 + 50 * b0) * s)


def split(t, y):
    return y[:t.n], y[t.n:2 * t.n], y[2 * t.n:]


def rhs(t, y):
    v, c, g = split(t, y)
    dv = v[t.j] - v[t.i]
    x = t.kappa * dv
    up, _ = bernoulli(x)
    turnover = t.production - t.decay * c
    ahead = c + t.lead * turnover
    flux = t.rate * g * (ahead[t.j] * up - ahead[t.i] * (up - x))      # B(-x) = B(x) - x
    a, b, _, _ = gate_rates(t, dv)
    fv = (t.coupling @ v - t.G_K / (1 + c / t.K_half) * (v - t.E_K) - t.G_L * (v - t.E_L)) / t.cm
    fc = turnover + t.into @ flux
    fg = a * (1 - g) - b * (g - t.gj_min)
    return np.concatenate([fv, fc, fg])


def jacobian(t, y):
    v, c, g = split(t, y)
    dv = v[t.j] - v[t.i]
    x = t.kappa * dv
    up, slope = bernoulli(x)
    down = up - x
    ahead, share = c + t.lead * (t.production - t.decay * c), 1 - t.lead * t.decay
    ci, cj, i, j = ahead[t.i], ahead[t.j], t.i, t.j
    h = 1 / (1 + c / t.K_half)
    k = t.rate * g
    f_ci, f_cj = -k * down * share, k * up * share
    f_dv = k * t.kappa * (cj * slope - ci * (slope - 1))
    f_g = t.rate * (cj * up - ci * down)
    a, b, da, db = gate_rates(t, dv)
    g_dv = da * (1 - g) - db * (g - t.gj_min)
    vi, vj = 1 / t.volume[i], -1 / t.volume[j]
    data = np.concatenate([
        (np.diag(t.coupling) - t.G_K * h - t.G_L) / t.cm, t.G_gj[i] / t.cm, t.G_gj[j] / t.cm,
        t.G_K * h * h / t.K_half * (v - t.E_K) / t.cm, np.zeros(t.n),
        np.full(t.n, -t.decay), vi * f_ci, vi * f_cj, vj * f_ci, vj * f_cj,
        -vi * f_dv, vi * f_dv, -vj * f_dv, vj * f_dv, vi * f_g, vj * f_g,
        -g_dv, g_dv, -(a + b)])
    return csc_matrix((data, (t._rows, t._cols)), shape=(t.size, t.size))


# ---- steady states ----

def rest(t, c):
    """The voltage and junctions at rest for a given Anion field, as a full state."""
    A = t.coupling - np.diag(t.G_K / (1 + c / t.K_half) + t.G_L)
    v = np.linalg.solve(A, -(t.G_K / (1 + c / t.K_half) * t.E_K + t.G_L * t.E_L))
    a, b, _, _ = gate_rates(t, v[t.j] - v[t.i])
    return np.concatenate([v, c, (a + b * t.gj_min) / (a + b)])


def reduced(t, c):
    """Rate of change of c with v and g at rest, and its exact Jacobian."""
    y = rest(t, c)
    J = jacobian(t, y)
    n = t.n
    vv, vc = J[:n, :n].toarray(), J[:n, n:2 * n].toarray()
    v_c = -np.linalg.solve(vv, vc)
    gate = J[2 * n:, 2 * n:].diagonal()
    g_c = -(J[2 * n:, :n] @ v_c) / gate[:, None]
    return y, rhs(t, y)[n:2 * n], (J[n:2 * n, n:2 * n].toarray() + J[n:2 * n, :n] @ v_c
                                   + J[n:2 * n, 2 * n:] @ g_c)


@one_thread
def newton(t, c, tol=1e-13, steps=40):
    """The steady state Newton's method reaches from c, or None.

    Steps are halved until the residual falls, and c stays positive.
    """
    y, f, J = reduced(t, c)
    size = np.abs(f).max()
    for _ in range(steps):
        if size < tol:
            return y
        d = np.linalg.solve(J, -f)
        scale = 1.0
        while True:
            new = c + scale * d
            if new.min() > 0:
                y2, f2, J2 = reduced(t, new)
                if np.abs(f2).max() < size:
                    break
            scale /= 2
            if scale < 1e-4:
                return y if size < 100 * tol else None      # rounding floor, or no progress
        c, y, f, J, size = new, y2, f2, J2, np.abs(f2).max()
    return y if size < 100 * tol else None


@one_thread
def eigenvalues(t, y):
    """All eigenvalues of the full system (1/s), largest real part first."""
    w = np.linalg.eigvals(jacobian(t, y).toarray())
    return w[np.argsort(-w.real)]


# ---- paths ----

def _tolerances(t):
    return np.r_[np.full(t.n, 1e-8), np.full(t.n, 1e-7), np.full(t.m, 1e-7)]


def follow(t, y, seconds, rtol=1e-6):
    """The state after `seconds`, and the lowest and highest voltage each cell had on the way.

    The steps are those solve_ivp would take, kept nowhere: a path that never
    settles takes millions. The extremes are read at the steps, start included.
    """
    s = BDF(lambda _, x: rhs(t, x), 0.0, y, seconds, rtol=rtol, atol=_tolerances(t), jac=lambda _, x: jacobian(t, x))
    low, high, message = y[:t.n].copy(), y[:t.n].copy(), None
    while s.status == "running":
        message = s.step()
        np.minimum(low, s.y[:t.n], out=low)
        np.maximum(high, s.y[:t.n], out=high)
    if s.status != "finished":
        raise RuntimeError(f"integration failed: {message}")
    return s.y, low, high


def integrate(t, y, seconds, t_eval=None, rtol=1e-6):
    """The state after `seconds`, or with t_eval the states at those times (one row each)."""
    if t_eval is None:
        return follow(t, y, seconds, rtol)[0]
    atol = _tolerances(t)
    s = solve_ivp(lambda _, x: rhs(t, x), (0.0, seconds), y, method="BDF", rtol=rtol, atol=atol,
                  jac=lambda _, x: jacobian(t, x), t_eval=t_eval)
    if not s.success:
        raise RuntimeError(f"integration failed: {s.message}")
    return s.y.T


def settle(t, y, close=1e-5, limit=1e6):
    """Follow the path from y until it is within `close` (V) of a stable steady state.

    Returns (state, slowest eigenvalue, seconds followed), or (None, None,
    seconds) if that has not happened by `limit`. An unstable state nearby
    does not end the run.
    """
    elapsed, span = 0.0, 500.0
    while elapsed < limit:
        span = min(span, limit - elapsed)
        y = integrate(t, y, span)
        elapsed += span
        span = min(1.5 * span, 2e4)
        found = newton(t, y[t.n:2 * t.n])
        if found is not None and np.abs(found - y)[:t.n].max() < close:
            slowest = eigenvalues(t, found)[0]
            if slowest.real < 0:
                return found, slowest, elapsed
    return None, None, elapsed


@njit
def _march(v, c, g, dv, seen, steps, i, j, rate, volume, kappa, G_gj, G_K, G_L, E_K, E_L, K_half, cm, dt,
           production, decay, lamb, a1, a2, vth, gmin):
    n = len(v)
    ms = dt * 1e3
    for step in range(steps):
        # The leak sees the Anion as it was; the flux sees it after turnover, with
        # the voltages and openings of the step before.
        at_leak = seen if step == 0 else c
        leak = G_K / (1 + at_leak / K_half) * (v - E_K) + G_L * (v - E_L)
        c = c + dt * (production - decay * c)
        x = kappa * dv
        x = np.where(x == 0.0, 1e-30, x)
        up = x / -np.expm1(-x)
        flux = rate * g * (c[j] * up - c[i] * (up - x))
        c = c + dt * (np.bincount(i, flux, n) - np.bincount(j, flux, n)) / volume
        dv = v[j] - v[i]
        pull = np.bincount(i, dv, n) - np.bincount(j, dv, n)
        mv = 1e3 * np.abs(dv)
        a = lamb * np.exp(-a1 * (mv - vth))
        b = lamb * np.exp(a2 * (mv - vth))
        b = b / (1 + 50 * b)
        g = (g + ms * (a + b * gmin)) / (1 + a * ms + b * ms)
        v = v + dt / cm * (G_gj * pull - leak)
    return v, c, g, dv


def march(t, y, steps, dv=None, seen=None, carry=False):
    """Take BETSE's own steps.

    Two things BETSE carries into the first step of a phase can be given, to
    follow a run that starts from an edited saved state exactly. dv is the
    voltage difference left by the step before, which the Anion flux uses;
    by default y's own. seen is the Anion field the K+ leak still sees: BETSE
    keeps a copy of the Anion at the membranes, which an edit of the saved
    state does not reach until the first step is under way; by default y's own.

    With carry, returns (state, dv): pass that dv to the next call and a march
    taken in parts is the same as one taken whole. Without it each part begins
    with y's own voltage difference, one step newer than BETSE would use.
    """
    v, c, g = (x.copy() for x in split(t, y))
    dv = v[t.j] - v[t.i] if dv is None else np.array(dv, dtype=float)
    seen = c.copy() if seen is None else np.array(seen, dtype=float)
    v, c, g, dv = _march(
        v, c, g, dv, seen, steps, t.i, t.j, t.rate, t.volume, t.kappa, t.G_gj, t.G_K, t.G_L, t.E_K,
        t.E_L, t.K_half, t.cm, t.dt, t.production, t.decay, t.gj_lamb, t.gj_a1, t.gj_a2,
        t.gj_vth, t.gj_min)
    state = np.concatenate((v, c, g))
    return (state, dv) if carry else state


# ---- starts ----

def anion_from_image(t, red):
    """The starting Anion field BETSE takes from a bitmap's red channel (0 to 255)."""
    image = np.flipud(np.asarray(red, dtype=float) / 255.0)
    rows, cols = (np.linspace(0, s - 1, k) for s, k in zip(image.shape, t.grid))
    r0, c0 = (np.minimum(x.astype(int), s - 2) for x, s in zip((rows, cols), image.shape))
    fr, fc = (rows - r0)[:, None], (cols - c0)[None, :]
    grid = ((1 - fr) * (1 - fc) * image[np.ix_(r0, c0)] + (1 - fr) * fc * image[np.ix_(r0, c0 + 1)]
            + fr * (1 - fc) * image[np.ix_(r0 + 1, c0)] + fr * fc * image[np.ix_(r0 + 1, c0 + 1)])
    return t.c_unit * (t.bitmap_map @ grid.ravel())


def begin(t, c, g=None):
    """The state in which BETSE starts a phase: voltage from the cells' charge."""
    return np.concatenate([t.v_start, c, np.ones(t.m) if g is None else g])
