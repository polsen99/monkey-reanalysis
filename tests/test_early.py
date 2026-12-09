"""Tests for early (early-trial measures vs later weighting). Synthetic trials only."""
import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

from monkey_reanalysis.early import early_measures, early_vs_later, later_share
from monkey_reanalysis.layout import layout_design, layout_features
from monkey_reanalysis.stimstats import simulate_uniform


def hand_f():
    # trial 0: conflict, chose L = magnitude-better, rewarded (p_chosen 0.1 -> luck +0.9, credit +0.9)
    # trial 1: conflict, chose R = magnitude-better? R has higher p -> chose probability-better, unrewarded
    #          (p_chosen 0.9 -> luck -0.9, followed p -> credit +0.9)
    # trial 2: not conflict (L better on both)
    t = pd.DataFrame({'monkey': 'F', 'session': 1, 'trial': [0, 1, 2],
                      'mag_L': [0.95, 0.95, 0.75], 'prob_L': [0.1, 0.1, 0.9],
                      'mag_R': [0.35, 0.35, 0.15], 'prob_R': [0.5, 0.9, 0.1],
                      'choice_L': [1, 0, 1], 'rewarded': [1, 0, 1], 'prob_top': [True, False, True]})
    return layout_features(t)


def test_early_measures_hand_example():
    e = early_measures(hand_f(), n=3).iloc[0]
    assert e.credit_m == pytest.approx(0.9)
    assert e.n_early_conflict == 2
    assert e.mean_m == pytest.approx(np.mean([0.95, 0.35, 0.95, 0.35, 0.75, 0.15]))
    assert e.rel_clarity == pytest.approx(np.mean([0.6, 0.6, 0.6]) - np.mean([0.4, 0.8, 0.8]))
    # only the first n trials count
    assert early_measures(hand_f(), n=1).iloc[0].credit_m == pytest.approx(0.9)
    assert early_measures(hand_f(), n=1).iloc[0].mean_p == pytest.approx(0.3)


def sim_f(w=(4, 4, 4, 4), n_sess=6, n=250, seed=0):
    t = simulate_uniform([n] * n_sess, n_sims=1, seed=seed).assign(monkey='F', choice_L=0, rewarded=0)
    f = layout_features(t)
    rng = np.random.default_rng(seed + 1)
    f['choice_L'] = rng.binomial(1, expit(layout_design(f).to_numpy() @ np.asarray(w, float)))
    p_ch = np.where(f.choice_L == 1, f.prob_L, f.prob_R)
    f['rewarded'] = rng.binomial(1, p_ch)
    return f


def test_later_share_and_no_overlap():
    f = sim_f(w=(6, 6, 2, 2), n_sess=4, n=2000)
    s = later_share(f, n=40)
    assert (s.n_later == 2000 - 40).all()
    assert s.m_share.between(0.68, 0.82).all()               # true share 12 / 16 = 0.75


def test_early_vs_later_shape_and_null():
    f = sim_f()
    d = early_vs_later(f, ns=(20, 40))
    assert len(d) == 12 and set(d.n) == {20, 40}
    assert d[['rel_clarity', 'mean_m', 'mean_p', 'm_share']].notna().all().all()
