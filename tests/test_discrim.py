"""Tests for discrim (cross-attribute discriminability model). Synthetic trials only."""
import numpy as np
import pytest
from scipy.special import expit

from monkey_reanalysis.discrim import CROSS, binned_m_better, boot_sessions, cross_design, fit_cross
from monkey_reanalysis.layout import LAYOUT_W, layout_features
from monkey_reanalysis.stimstats import simulate_uniform


def sim_trials(n=20000, n_sess=20, beta=(5, 3, 5, 3, 0, 0), seed=0):
    """Uniform trials in n_sess sessions, choices simulated from the cross-term model with coefficients beta."""
    t = simulate_uniform([n // n_sess] * n_sess, n_sims=1, seed=seed).assign(choice_L=0, rewarded=0)
    f = layout_features(t)
    X = cross_design(f)
    f['choice_L'] = np.random.default_rng(seed + 1).binomial(1, expit(X.to_numpy() @ np.asarray(beta, float)))
    return f


def test_cross_columns_vanish_with_own_difference():
    f = sim_trials(4000)
    X = cross_design(f)
    assert list(X.columns) == LAYOUT_W + CROSS
    assert (X.loc[f.dp == 0, 'c_p'] == 0).all() and (X.loc[f.dm == 0, 'c_m'] == 0).all()
    # |dm| is centred within session
    adm_c = X.c_p[f.dp != 0] / f.dp[f.dp != 0]
    assert abs(adm_c.mean()) < 0.05


@pytest.mark.parametrize('c', [(0.0, 0.0), (-4.0, -2.0)])
def test_recovers_planted_cross_terms(c):
    beta = (5, 3, 5, 3) + c
    fit = fit_cross(sim_trials(beta=beta)).iloc[0]
    for k, true in zip(LAYOUT_W + CROSS, beta):
        assert fit[k] == pytest.approx(true, abs=4 * fit[f'se_{k}'])


def test_boot_and_bins_run():
    f = sim_trials(2000, n_sess=10).assign(monkey='F')
    b = boot_sessions(f, lambda g: fit_cross(g).iloc[0].c_p, n_boot=5)
    assert len(b) == 5 and np.isfinite(b).all()
    out = binned_m_better(f, {'model': np.full(len(f), 0.5)}, n_boot=50)
    assert set(out.index) <= {-0.6, -0.4, -0.2, 0.0, 0.2, 0.4, 0.6}
    assert (out.lo <= out.p + 1e-9).all() and (out.p <= out.hi + 1e-9).all()
    assert np.allclose(out.model, 0.5)
