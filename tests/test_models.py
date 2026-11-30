"""Unit tests for PT likelihoods. Synthetic trials only: no data files needed."""
import numpy as np
import pytest

from monkey_reanalysis.models import nll_pt1, nll_pt2, nll_pt3, nll_pt3_asis, simulate_choices, sv

MAGS = [0.15, 0.35, 0.55, 0.75, 0.95]
PROBS = [0.1, 0.3, 0.5, 0.7, 0.9]
PARAM_SETS = [(1.0, 1.0, 1.0), (0.48, 0.23, 10.0), (0.3, 0.2, 100.0)]   # (alpha, gamma, theta)


@pytest.fixture
def trials():
    """50 random trials with the task's cue levels: (mag_L, prob_L, mag_R, prob_R, choice_L)."""
    rng = np.random.default_rng(0)
    n = 50
    offers = (rng.choice(MAGS, n), rng.choice(PROBS, n), rng.choice(MAGS, n), rng.choice(PROBS, n))
    choice_L = rng.integers(0, 2, n)
    return (*offers, choice_L)


@pytest.mark.parametrize('params', PARAM_SETS)
def test_pt2_no_lapse_equals_pt1(trials, params):
    """delta = 0 must reduce model 2 to model 1 (nesting)."""
    assert np.isclose(nll_pt2((*params, 0.0), *trials), nll_pt1(params, *trials))


def test_pt2_no_lapse_finite_at_large_z():
    """delta = 0, |z| > 37: 1 - expit(z) rounds to 0, so a naive P(right) gives -inf log-lik.
    One unlikely right choice must still give a finite NLL equal to nll_pt1."""
    one = np.ones(1)
    args = (0.95 * one, 0.9 * one, 0.15 * one, 0.1 * one, np.zeros(1, dtype=int))   # z ~ +80, chose right
    params = (1.0, 1.0, 100.0)
    assert np.isfinite(nll_pt2((*params, 0.0), *args))
    assert np.isclose(nll_pt2((*params, 0.0), *args), nll_pt1(params, *args))


@pytest.mark.parametrize('params', PARAM_SETS)
def test_pt2_full_lapse_is_coin_flip(trials, params):
    """delta = 1 means every choice is random: NLL = n * ln 2, whatever the other params."""
    n = len(trials[-1])
    assert np.isclose(nll_pt2((*params, 1.0), *trials), n * np.log(2))


def test_pt1_linear_is_logistic_on_ev(trials):
    """alpha = gamma = 1 -> SV = EV, so nll_pt1 is a no-intercept logistic NLL on EV_L - EV_R."""
    mag_L, prob_L, mag_R, prob_R, y = trials
    theta = 4.3
    p = 1 / (1 + np.exp(-theta * (mag_L * prob_L - mag_R * prob_R)))
    by_hand = -np.sum(y * np.log(p) + (1 - y) * np.log(1 - p))
    assert np.isclose(nll_pt1((1.0, 1.0, theta), *trials), by_hand)


def test_simulate_choices_matches_model():
    """Simulated P(left) per offer pair should match the model's P(left) (many draws)."""
    params = (0.5, 0.5, 5.0)
    n = 200_000
    mag_L, prob_L = np.full(n, 0.75), np.full(n, 0.5)       # one fixed offer pair, repeated
    mag_R, prob_R = np.full(n, 0.35), np.full(n, 0.9)
    sim = simulate_choices(params, mag_L, prob_L, mag_R, prob_R, np.random.default_rng(1))
    sv_L = 0.75 ** 0.5 * np.exp(-(-np.log(0.5)) ** 0.5)
    sv_R = 0.35 ** 0.5 * np.exp(-(-np.log(0.9)) ** 0.5)
    p_left = 1 / (1 + np.exp(-5.0 * (sv_L - sv_R)))
    assert abs(sim.mean() - p_left) < 0.005                 # ~4.5 SE at n = 200k


# ---------------------------------------------------------------- model 3

@pytest.mark.parametrize('lapse_sign', [-1, 1])
@pytest.mark.parametrize('params', PARAM_SETS)
def test_pt3_no_stickiness_equals_pt2(trials, params, lapse_sign):
    """zeta = 0 must reduce model 3 to model 2 (lapse term -> delta / 2), for either lapse sign."""
    delta = 0.2
    assert np.isclose(nll_pt3((*params, delta, 0.0), *trials, lapse_sign=lapse_sign),
                      nll_pt2((*params, delta), *trials))


@pytest.mark.parametrize('params', PARAM_SETS)
def test_pt3_asis_reduces_to_pt1(trials, params):
    """delta = zeta = 0 must reduce the authors' model 3 to model 1."""
    assert np.isclose(nll_pt3_asis((*params, 0.0, 0.0), *trials), nll_pt1(params, *trials))


@pytest.mark.parametrize('params5', [(0.48, 0.23, 10.0, 0.1, 0.1), (0.7, 0.5, 5.0, 0.3, -0.1)])
def test_pt3_asis_matches_matlab_loop(trials, params5):
    """nll_pt3_asis must equal a literal translation of fit_ProspectTheory3.m (lapse term set to 0).

    MATLAB: choice = 1 (left) / 2 (right); perseveranceL(i) = choice(i-1)==choice(i) & choice(i)==1;
    probL = (1-delta) * 1/(1+exp(-theta*(valL - valR + persL*zeta))); same for R; energy = -sum log probPT(chosen).
    """
    mag_L, prob_L, mag_R, prob_R, choice_L = trials
    alpha, gamma, theta, delta, zeta = params5
    choice = np.where(choice_L == 1, 1, 2)
    n = len(choice)
    pers_L, pers_R = np.zeros(n), np.zeros(n)
    for i in range(1, n):
        pers_L[i] = (choice[i - 1] == choice[i]) and (choice[i] == 1)
        pers_R[i] = (choice[i - 1] == choice[i]) and (choice[i] == 2)
    val_L, val_R = sv(mag_L, prob_L, alpha, gamma), sv(mag_R, prob_R, alpha, gamma)
    p_L = (1 - delta) / (1 + np.exp(-theta * (val_L - val_R + pers_L * zeta)))
    p_R = (1 - delta) / (1 + np.exp(-theta * (val_R - val_L + pers_R * zeta)))
    by_hand = -sum(np.log(p_L[t] if choice[t] == 1 else p_R[t]) for t in range(n))
    assert np.isclose(nll_pt3_asis(params5, *trials), by_hand)


@pytest.mark.parametrize('lapse_sign', [-1, 1])
def test_pt3_stickiness_helps_repeaters(lapse_sign):
    """Offers carry no information (identical options) and the monkey always picks left:
    the previous-choice term is all that predicts it, so NLL must fall as zeta grows (delta = 0)."""
    n = 40
    same = np.full(n, 0.5)
    args = (same, same, same, same, np.ones(n, dtype=int))
    nlls = [nll_pt3((0.5, 0.5, 10.0, 0.0, z), *args, lapse_sign=lapse_sign) for z in (0.0, 0.5, 1.0)]
    assert nlls[0] > nlls[1] > nlls[2]


def test_pt3_asis_leak_always_rewards_zeta(trials):
    """The authors' leak: rep_t uses the current choice, so with uninformative offers a positive zeta
    raises P(chosen) on every repeat trial and lowers NLL for ANY choice sequence (here: random)."""
    n = len(trials[-1])
    same = np.full(n, 0.5)
    args = (same, same, same, same, trials[-1])
    assert nll_pt3_asis((0.5, 0.5, 10.0, 0.1, 0.1), *args) < nll_pt3_asis((0.5, 0.5, 10.0, 0.1, 0.0), *args)


@pytest.mark.parametrize('lapse_sign', [-1, 1])
def test_pt3_no_leak_alternating_choices(lapse_sign):
    """Fixed model, no leak: a monkey that always switches sides is predicted by zeta < 0,
    so zeta > 0 must make the fit worse (the as-is model would call it neutral: rep = 0 always)."""
    n = 40
    same = np.full(n, 0.5)
    args = (same, same, same, same, np.arange(n) % 2)
    nll = lambda z: nll_pt3((0.5, 0.5, 10.0, 0.0, z), *args, lapse_sign=lapse_sign)
    assert nll(-0.5) < nll(0.0) < nll(0.5)
