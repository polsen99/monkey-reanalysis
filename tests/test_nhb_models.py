"""Unit tests for the NHB 2019 models (nll_hybrid + make_nll wrappers).

Mostly synthetic trials (no data needed); the last test uses real data and is skipped without it.
"""
import numpy as np
import pandas as pd
import pytest

from monkey_reanalysis.data import REPO
from monkey_reanalysis.models import (
    HYBRID_PARAMS,
    NHB_MODELS,
    make_nll,
    nll_hybrid,
    nll_pt1,
    session_arrays,
    u,
    w,
)

MAGS = [0.15, 0.35, 0.55, 0.75, 0.95]
PROBS = [0.1, 0.3, 0.5, 0.7, 0.9]
RHO_GAMMA_OMEGA = [(1.0, 1.0, 1.0), (0.48, 0.23, 10.0), (0.3, 0.2, 100.0)]   # (rho, gamma, omega)


@pytest.fixture
def trials():
    """50 random trials with the task's cue levels: (mag_L, prob_L, mag_R, prob_R, choice_L)."""
    rng = np.random.default_rng(0)
    n = 50
    offers = (rng.choice(MAGS, n), rng.choice(PROBS, n), rng.choice(MAGS, n), rng.choice(PROBS, n))
    choice_L = rng.integers(0, 2, n)
    return (*offers, choice_L)


def logistic_nll(z, y):
    """NLL of choices y given logits z, as -sum[y log p + (1-y) log(1-p)] (a different form from the
    models' y*z - log(1+e^z)). log p and log(1-p) via logaddexp: the naive 1 - p rounds to 0 for z > ~37."""
    log_p, log_1mp = -np.logaddexp(0, -z), -np.logaddexp(0, z)
    return -np.sum(y * log_p + (1 - y) * log_1mp)


# --- multiplicative = PT1 -------------------------------------------------------------------

@pytest.mark.parametrize('rho, gamma, omega', RHO_GAMMA_OMEGA)
def test_multiplicative_su_equals_pt1(trials, rho, gamma, omega):
    """Multiplicative SU is PT1 with omega_sum in theta's place. Note the different param ORDER:
    multiplicative SU = (omega_sum, rho, gamma), PT1 = (alpha, gamma, theta)."""
    nll, names = NHB_MODELS[('multiplicative', 'SU')]
    assert names == ('omega_sum', 'rho', 'gamma')
    assert np.isclose(nll((omega, rho, gamma), *trials), nll_pt1((rho, gamma, omega), *trials))


# --- additive = Eq 3 ------------------------------------------------------------------------

@pytest.mark.parametrize('rho, gamma, omega', RHO_GAMMA_OMEGA)
@pytest.mark.parametrize('beta_m', [0.0, 0.3, 1.0])
def test_additive_su_equals_eq3_by_hand(trials, rho, gamma, omega, beta_m):
    """beta form -> omega form: omega_m = omega_sum * beta_m, omega_p = omega_sum * (1 - beta_m).
    SV = omega_m * u(m) + omega_p * w(p) (NHB Eq 3), P(left) = sigmoid(SV_L - SV_R)."""
    mag_L, prob_L, mag_R, prob_R, y = trials
    omega_m, omega_p = omega * beta_m, omega * (1 - beta_m)
    sv_L = omega_m * mag_L ** rho + omega_p * np.exp(-(-np.log(prob_L)) ** gamma)
    sv_R = omega_m * mag_R ** rho + omega_p * np.exp(-(-np.log(prob_R)) ** gamma)
    nll, _ = NHB_MODELS[('additive', 'SU')]
    assert np.isclose(nll((omega, beta_m, rho, gamma), *trials), logistic_nll(sv_L - sv_R, y))


# --- hybrid endpoints and the dead parameter ------------------------------------------------

@pytest.mark.parametrize('rho, gamma, omega', RHO_GAMMA_OMEGA)
def test_hybrid_endpoints(trials, rho, gamma, omega):
    """beta_mult = 0 -> additive, beta_mult = 1 -> multiplicative (Eq 7)."""
    beta_m = 0.3
    add, _ = NHB_MODELS[('additive', 'SU')]
    mult, _ = NHB_MODELS[('multiplicative', 'SU')]
    assert np.isclose(nll_hybrid((omega, beta_m, 0.0, rho, gamma), *trials), add((omega, beta_m, rho, gamma), *trials))
    assert np.isclose(nll_hybrid((omega, beta_m, 1.0, rho, gamma), *trials), mult((omega, rho, gamma), *trials))


def test_beta_m_dead_when_multiplicative(trials):
    """With beta_mult = 1, beta_m does not enter SV: every beta_m gives the same NLL.
    This is why the multiplicative wrapper must not expose beta_m as a free parameter."""
    vals = [nll_hybrid((10.0, bm, 1.0, 0.5, 0.5), *trials) for bm in (0.0, 0.2, 0.7, 1.0)]
    assert np.allclose(vals, vals[0])


# --- flavours -------------------------------------------------------------------------------

def test_ev_flavour_is_identity_u_w(trials):
    """EV fixes rho = gamma = 1, so u(m) = m and w(p) = p (the Prelec form is exactly p at gamma = 1)."""
    m, p = np.array(MAGS), np.array(PROBS)
    assert np.allclose(u(m, 1.0), m)
    assert np.allclose(w(p, 1.0), p)
    mag_L, prob_L, mag_R, prob_R, y = trials
    omega = 7.0
    nll, _ = NHB_MODELS[('multiplicative', 'EV')]
    assert np.isclose(nll((omega,), *trials), logistic_nll(omega * (mag_L * prob_L - mag_R * prob_R), y))


@pytest.mark.parametrize('structure', ['additive', 'multiplicative', 'hybrid'])
def test_flavours_are_nested(trials, structure):
    """SU at rho = 1 equals EV+PW; at gamma = 1 equals EU; at both = 1 equals EV."""
    su, _ = NHB_MODELS[(structure, 'SU')]
    evpw, _ = NHB_MODELS[(structure, 'EV+PW')]
    eu, _ = NHB_MODELS[(structure, 'EU')]
    ev, _ = NHB_MODELS[(structure, 'EV')]
    head = {'additive': (8.0, 0.4), 'multiplicative': (8.0,), 'hybrid': (8.0, 0.4, 0.6)}[structure]
    assert np.isclose(su((*head, 1.0, 0.3), *trials), evpw((*head, 0.3), *trials))
    assert np.isclose(su((*head, 0.6, 1.0), *trials), eu((*head, 0.6), *trials))
    assert np.isclose(su((*head, 1.0, 1.0), *trials), ev(head, *trials))


# --- the factory itself ---------------------------------------------------------------------

def test_free_param_names():
    """Each of the 12 models exposes exactly the parameters it should, in HYBRID_PARAMS order."""
    expected = {
        'additive': ('omega_sum', 'beta_m'),
        'multiplicative': ('omega_sum',),
        'hybrid': ('omega_sum', 'beta_m', 'beta_mult'),
    }
    flavour_extra = {'EV': (), 'EV+PW': ('gamma',), 'EU': ('rho',), 'SU': ('rho', 'gamma')}
    assert len(NHB_MODELS) == 12
    for (s, f), (_, names) in NHB_MODELS.items():
        assert names == expected[s] + flavour_extra[f], (s, f)
        assert list(names) == [n for n in HYBRID_PARAMS if n in names]   # order preserved


def test_make_nll_rejects_bad_input(trials):
    with pytest.raises(ValueError, match='unknown'):
        make_nll({'alpha': 1.0})                    # PT1 name, not an NHB one
    nll, _ = make_nll({'beta_mult': 1, 'beta_m': 0.5})
    with pytest.raises(ValueError, match='expected'):
        nll((1.0, 0.5), *trials)                    # needs 3 free params (omega_sum, rho, gamma)


# --- real data ------------------------------------------------------------------------------

@pytest.mark.skipif(not (REPO / 'config.local.toml').exists(), reason='no local data')
def test_multiplicative_su_reproduces_pt1_high_theta_fits():
    """At the saved PT1 theta <= 100 fits, multiplicative SU gives the same NLL on every session."""
    from monkey_reanalysis.data import load_trials
    fits = pd.read_csv(REPO / 'results' / 'pt1_fits_high_theta.csv')
    trials = load_trials()
    nll, _ = NHB_MODELS[('multiplicative', 'SU')]
    for r in fits.itertuples():
        arrays = session_arrays(trials[(trials.monkey == r.monkey) & (trials.session == r.session)])
        assert np.isclose(nll((r.theta, r.alpha, r.gamma), *arrays), r.nll), (r.monkey, r.session)


# --- fit settings -----------------------------------------------------------------------------

def test_nhb_fit_kwargs_order_and_pt1_match():
    """Bounds/start line up with each model's names; multiplicative SU = PT1 theta <= 100 (reordered)."""
    from monkey_reanalysis.fit import BOUNDS_PT1_HIGH_THETA, nhb_fit_kwargs
    for s, f in NHB_MODELS:
        kw = nhb_fit_kwargs(s, f)
        assert len(kw['names']) == len(kw['bounds']) == len(kw['start']), (s, f)
    kw = nhb_fit_kwargs('multiplicative', 'SU')
    a, g, t = BOUNDS_PT1_HIGH_THETA                 # PT1 order (alpha, gamma, theta)
    assert kw['bounds'] == [t, a, g]                # NHB order (omega_sum, rho, gamma)
    assert kw['start'] == (10.0, 1.0, 1.0)


# --- scaled beta_mult --------------------------------------------------------------------------

from scipy.optimize import minimize
from monkey_reanalysis.models import beta_mult_scaled, simulate_choices  # noqa: E402


@pytest.mark.parametrize('scale', ['sd', 'meanabs'])
def test_beta_scaled_endpoints_and_monotonic(trials, scale):
    """beta_mult = 0 -> 0, = 1 -> 1, and increasing in beta_mult (rho, gamma, beta_m fixed)."""
    offers = trials[:4]
    f = lambda b: beta_mult_scaled((10.0, 0.4, b, 0.6, 0.5), *offers, scale=scale)
    assert f(0.0) == 0.0 and np.isclose(f(1.0), 1.0)
    vals = [f(b) for b in np.linspace(0, 1, 11)]
    assert np.all(np.diff(vals) > 0)


def test_beta_scaled_unchanged_when_scales_equal():
    """If dA and dP have the same scale, rescaling changes nothing. With beta_m = 1 and p = 1 on both sides
    (w(1) = 1), A = u(m) = P, so dA == dP exactly and beta_scaled == beta_mult."""
    rng = np.random.default_rng(3)
    mL, mR = rng.choice(MAGS, 40), rng.choice(MAGS, 40)
    ones = np.ones(40)
    for scale in ('sd', 'meanabs'):
        b, sA, sP = beta_mult_scaled((1.0, 1.0, 0.3, 0.7, 0.5), mL, ones, mR, ones, scale=scale, return_scales=True)
        assert np.isclose(sA, sP) and np.isclose(b, 0.3)


def test_scaled_hybrid_is_reparameterization():
    """Hybrid EV (beta_m fixed) fit as omega_sum, beta_mult on raw dA, dP reaches the same min NLL as a fit with
    free weights on the SD-normalised terms, c_A * dA/sA + c_P * dP/sP. So the scaled beta_mult needs no refit,
    and it equals c_P / (c_A + c_P) of the normalised fit."""
    rng = np.random.default_rng(0)
    n = 4000
    mL, pL, mR, pR = (rng.choice(MAGS, n), rng.choice(PROBS, n), rng.choice(MAGS, n), rng.choice(PROBS, n))
    beta_m = 0.5
    A = lambda m, p: beta_m * m + (1 - beta_m) * p
    dA, dP = A(mL, pL) - A(mR, pR), mL * pL - mR * pR
    z_true = 8.0 * (0.6 * dA + 0.4 * dP)
    y = (rng.random(n) < 1 / (1 + np.exp(-z_true))).astype(int)

    stable = lambda z: -np.sum(y * z - np.logaddexp(0, z))
    raw = minimize(lambda q: stable(q[0] * ((1 - q[1]) * dA + q[1] * dP)), x0=[5, 0.5],
                   bounds=[(0, 100), (0, 1)], method='L-BFGS-B')
    sA, sP = dA.std(), dP.std()
    norm = minimize(lambda c: stable(c[0] * dA / sA + c[1] * dP / sP), x0=[1, 1],
                    bounds=[(0, None), (0, None)], method='L-BFGS-B')
    assert np.isclose(raw.fun, norm.fun, atol=1e-4)
    b_scaled = beta_mult_scaled((raw.x[0], beta_m, raw.x[1], 1.0, 1.0), mL, pL, mR, pR)
    assert np.isclose(b_scaled, norm.x[1] / norm.x.sum(), atol=1e-3)
