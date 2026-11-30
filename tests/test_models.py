"""Unit tests for PT likelihoods. Synthetic trials only: no data files needed."""
import numpy as np
import pytest

from monkey_reanalysis.models import nll_pt1, nll_pt2, simulate_choices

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
