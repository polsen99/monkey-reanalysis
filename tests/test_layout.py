"""Tests for layout.py (top/bottom cue layout, RT, layout CV models) and the RT column of load_trials."""
import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

from monkey_reanalysis.data import REPO, _rt_from_codes
from monkey_reanalysis.layout import (CV_MODELS, LAYOUT_W, _nll, _sv_parts, cv_layout_models, fit_layout, fit_logit,
                                      layout_design, layout_features, simulate_ddm)
from monkey_reanalysis.models import nll_pt1
from monkey_reanalysis.stimstats import simulate_uniform


def layout_trials(n=4000, weights=(6.0, 3.0, 6.0, 3.0), seed=0, sessions=1):
    """Uniform trials with choices simulated from the layout-weight model (w_m_bot, w_m_top, w_p_bot, w_p_top)."""
    rng = np.random.default_rng(seed)
    df = simulate_uniform([n // sessions] * sessions, n_sims=1, seed=seed).assign(monkey='F')
    f = layout_features(df.assign(choice_L=0, rewarded=0))
    z = layout_design(f, intercepts='none').to_numpy() @ np.array(weights)
    df = f[list(df.columns)].copy()
    df['choice_L'] = (rng.random(len(df)) < expit(z)).astype(int)
    df['rewarded'] = 0
    df['rt'] = rng.uniform(300, 900, len(df))
    return df


def test_rt_from_codes():
    codes = [np.array([[9, 0], [62, 900], [4, 1450], [72, 2000]]), np.array([[62, 100], [4, 400]])]
    assert _rt_from_codes(codes).tolist() == [550.0, 300.0]
    with pytest.raises(AssertionError):
        _rt_from_codes([np.array([[62, 100], [62, 150], [4, 400]])])


def test_fit_logit_recovers_coefficients():
    rng = np.random.default_rng(1)
    X = np.column_stack([np.ones(20000), rng.normal(size=20000), rng.normal(size=20000)])
    beta = np.array([0.3, 1.5, -0.8])
    y = (rng.random(20000) < expit(X @ beta)).astype(float)
    coef, se, nll = fit_logit(X, y)
    assert np.all(np.abs(coef - beta) < 4 * se) and np.all(se < 0.05)


def test_layout_design_hand_example():
    f = pd.DataFrame({'monkey': 'F', 'session': 1, 'dm': [0.4, 0.4], 'dp': [-0.2, -0.2], 'm_bottom': [True, False]})
    X = layout_design(f, intercepts='none')
    # trial 0: m on bottom, p on top; trial 1: m on top, p on bottom
    assert X.to_dict('list') == {'w_m_bot': [0.4, 0.0], 'w_m_top': [0.0, 0.4], 'w_p_bot': [0.0, -0.2], 'w_p_top': [-0.2, 0.0]}
    assert 'b0_F_1' in layout_design(f, intercepts='session')


def test_layout_features_conflict_columns_and_bins():
    f = layout_features(layout_trials(n=1200, sessions=2))
    conf = f.conflict
    assert f.loc[~conf, 'chose_bottom_better'].isna().all() and f.loc[conf, 'chose_bottom_better'].notna().all()
    # bottom-better and p-better agree exactly when p is on the bottom (m_bottom False)
    c = f[conf]
    assert ((c.chose_bottom_better == c.chose_p_better) == ~c.m_bottom).all()
    counts = f[f.rt_ok].groupby(['session', 'rt_bin']).size()
    assert counts.groupby('session').agg(lambda x: x.max() - x.min()).max() <= 1   # equal-size RT bins per session
    assert set(f.trial_third) == {0, 1, 2}
    halves = f[f.rt_ok].groupby(['session', 'rt_half']).size().unstack()
    assert ((halves[0] - halves[1]).abs() <= 1).all()                              # median split per session
    assert (f[f.rt_ok].groupby(['session', 'rt_half']).rt.max().unstack()[0]
            <= f[f.rt_ok].groupby(['session', 'rt_half']).rt.min().unstack()[1]).all()   # fast half is faster


def test_fit_layout_recovers_weights():
    true = (6.0, 3.0, 5.0, 2.5)
    r = fit_layout(layout_features(layout_trials(n=20000, weights=true)), intercepts='single').iloc[0]
    for k, t in zip(LAYOUT_W, true):
        assert abs(r[k] - t) < 4 * r[f'se_{k}']
    assert r.top_share == pytest.approx(5.5 / 16.5, abs=0.03)


def test_no_layout_effect_gives_half_share():
    r = fit_layout(layout_features(layout_trials(n=20000, weights=(5, 5, 4, 4))), intercepts='single').iloc[0]
    assert r.top_share == pytest.approx(0.5, abs=0.03) and abs(r.BI) < 0.1


def test_ddm_fixed_weights_keeps_ratio_across_rt_bins():
    """Fixed-weight DDM: choice given drift doesn't depend on decision time, so the top:bottom share is the
    same in fast and slow trials. A late-entering top attribute makes fast trials ignore the top cue."""
    base = layout_trials(n=30000, seed=2)
    fixed = layout_features(simulate_ddm(base, v_bot=5, v_top=2.5, seed=0))
    sh = fit_layout(fixed, by=('rt_bin',), intercepts='single').set_index('rt_bin').top_share.drop(-1, errors='ignore')
    assert np.ptp(sh) < 0.08 and sh.mean() == pytest.approx(1 / 3, abs=0.05)
    late = layout_features(simulate_ddm(base, v_bot=3.7, v_top=3.7, top_onset=0.2, seed=0))
    sh2 = fit_layout(late, by=('rt_bin',), intercepts='single').set_index('rt_bin').top_share.drop(-1, errors='ignore')
    assert sh2.iloc[0] < 0.1 and sh2.iloc[-1] > sh2.iloc[0] + 0.25
    assert (fixed.rt >= 300).all()


def test_cv_models_nesting():
    rng = np.random.default_rng(0)
    n = 50
    mL, pL, mR, pR = (rng.choice([0.15, 0.35, 0.55, 0.75, 0.95], n), rng.choice([0.1, 0.3, 0.5, 0.7, 0.9], n),
                      rng.choice([0.15, 0.35, 0.55, 0.75, 0.95], n), rng.choice([0.1, 0.3, 0.5, 0.7, 0.9], n))
    mb = rng.integers(0, 2, n).astype(float)
    a = (mL, pL, mR, pR, mb)
    np.testing.assert_allclose(_sv_parts([4, 3], 'add_EV', *a), _sv_parts([4, 4, 3, 3], 'add_EV_layout', *a))
    np.testing.assert_allclose(_sv_parts([7], 'mult_EV', *a), _sv_parts([7, 7], 'mult_EV_layout', *a))
    np.testing.assert_allclose(_sv_parts([4, 3, 1.5, 0.7], 'add_SU', *a),
                               _sv_parts([4, 4, 3, 3, 1.5, 0.7], 'add_SU_layout', *a))
    np.testing.assert_allclose(_sv_parts([9, 0.8, 0.6], 'mult_SU', *a),
                               _sv_parts([9, 0.8, 0.8, 0.6, 0.6], 'mult_SU_layout', *a))
    # mult_SU is PT model 1 (params alpha, gamma, theta there)
    y = rng.integers(0, 2, n).astype(float)
    assert _nll([9, 0.8, 0.6], 'mult_SU', a, y) == pytest.approx(nll_pt1([0.8, 0.6, 9], mL, pL, mR, pR, y))
    for model, bounds in CV_MODELS.items():           # bounds list has exactly one entry per model parameter
        mid = [(lo + hi) / 2 for lo, hi in bounds]
        assert np.isfinite(_sv_parts(mid, model, *a)).all()
        with pytest.raises(ValueError):
            _sv_parts(mid + [1.0], model, *a)


def test_cv_layout_models_runs_and_layout_model_wins_when_true():
    df = layout_trials(n=1500, weights=(7, 2, 7, 2), seed=3)
    cv = cv_layout_models(df, k=5, n_random=1, models=['add_EV', 'add_EV_layout'])
    assert len(cv) == 2 * 5 and (cv.groupby('model').n_test.sum() == 1500).all()
    tot = cv.groupby('model').test_nll.sum()
    assert tot['add_EV_layout'] < tot['add_EV']


@pytest.mark.skipif(not (REPO / 'config.local.toml').exists(), reason='no local data')
def test_real_rt_column():
    from monkey_reanalysis.data import load_trials
    d = load_trials()
    assert d.rt.notna().all() and 400 < d.rt.median() < 700
    assert d.rt.between(200, 2000).mean() > 0.99

