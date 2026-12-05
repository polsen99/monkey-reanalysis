"""Tests for stimstats (part 2, step 0). Synthetic trials, plus one real-data check if data is available."""
import numpy as np
import pandas as pd
import pytest

from monkey_reanalysis.data import REPO
from monkey_reanalysis.stimstats import (pair_table, session_stats, simulate_uniform, trial_features,
                                         uniformity_tests)


def hand_df():
    #            conflict      tie in m (float noise)   dominated (L better in both)
    return pd.DataFrame({
        'monkey': 'F', 'session': 1, 'trial': [0, 1, 2],
        'mag_L':  [0.95,         0.5499999999999999,     0.75],
        'prob_L': [0.1,          0.3,                    0.9],
        'mag_R':  [0.35,         0.55,                   0.15],
        'prob_R': [0.5,          0.7,                    0.1],
        'choice_L': [1, 0, 1],
        'rewarded': [0, 1, 1],
        'prob_top': [True, False, True],
    })


def test_trial_features_hand_example():
    f = trial_features(hand_df())
    assert f.conflict.tolist() == [True, False, False]
    assert f.tie_m.tolist() == [False, True, False]      # 0.5499999 rounds to 0.55: a real tie, not conflict
    assert f.tie_p.tolist() == [False, False, False]
    assert np.allclose(f.dm, [0.6, 0.0, 0.6]) and np.allclose(f.dp, [-0.4, -0.4, 0.8])
    assert np.allclose(f.dEV, [0.095 - 0.175, 0.165 - 0.385, 0.675 - 0.015])
    assert f.m_chosen.tolist() == [0.95, 0.55, 0.75]
    # juice before trial t: trial 0 nothing; trial 1 gets trial 0 (unrewarded) = 0; trial 2 gets trial 1 = 0.55
    assert np.allclose(f.juice_cum, [0.0, 0.0, 0.55])
    # prob on top -> magnitude is the bottom cue
    assert np.allclose(f.bottom_attr_diff, [0.6, -0.4, 0.6]) and np.allclose(f.top_attr_diff, [-0.4, 0.0, 0.8])


def test_juice_no_leakage_and_resets_per_session():
    df = hand_df()
    flipped = df.assign(choice_L=[1, 0, 0], rewarded=[0, 1, 0])   # change only the LAST trial's choice/outcome
    assert np.allclose(trial_features(df).juice_cum, trial_features(flipped).juice_cum)
    two = pd.concat([df, df.assign(session=2)], ignore_index=True)
    f = trial_features(two)
    assert np.allclose(f.juice_cum, [0, 0, 0.55] * 2)
    assert f.trial_idx.tolist() == [0, 1, 2] * 2


def test_ev_identity():
    f = trial_features(simulate_uniform([500], n_sims=1, seed=3))
    assert np.allclose(f.dEV, f.pbar * f.dm + f.mbar * f.dp, atol=1e-6)


def test_uniform_null_matches_analytic_values():
    """Independent uniform draws: P(tie) = 1/5 per attribute, P(conflict) = (4/5)^2 / 2 = 0.32, corr(dm, dp) = 0."""
    st = session_stats(simulate_uniform([20000], n_sims=1, seed=0)).iloc[0]
    assert st.n_tie_m / st.n_trials == pytest.approx(0.2, abs=0.01)
    assert st.n_identical / st.n_trials == pytest.approx(0.04, abs=0.005)
    assert st.frac_conflict == pytest.approx(0.32, abs=0.01)
    assert abs(st.corr_dm_dp) < 0.02 and abs(st.corr_m_p_within) < 0.02
    assert st.sd_ratio_dm_dp == pytest.approx(1, abs=0.02)        # same 5-level spacing for m and p
    assert np.isnan(st.corr_trial_juice)                          # no choices in simulated trials


def test_session_stats_rows_first_n_and_ranges():
    sim = simulate_uniform([230, 180], n_sims=3, seed=1)
    st = session_stats(sim)
    assert len(st) == 6 and sorted(st.n_trials) == [180] * 3 + [230] * 3
    assert (st.frac_conflict.between(0, 1)).all() and (st.r2_dEV_int.between(0, 1)).all()
    early = session_stats(sim, first_n=40)
    assert (early.n_trials == 40).all() and (early.first_n == 40).all()


def test_pair_table_and_uniformity():
    sim = simulate_uniform([12000], n_sims=1, seed=2)
    tab = pair_table(sim)
    assert tab.shape == (25, 25) and tab.to_numpy().sum() == 12000
    u = uniformity_tests(sim).iloc[0]
    assert u.options_p > 0.001 and u.pairs_p > 0.001 and u.independence_p > 0.001
    biased = sim.assign(mag_R=sim.mag_L)              # right magnitude copies left: clearly not independent
    assert uniformity_tests(biased).iloc[0].independence_p < 1e-10


def test_layout_choice_summaries():
    """Simulated chooser who always follows the BOTTOM cue on conflict trials -> p_bottom_wins = 1,
    picks the higher-p option only when p is on the bottom."""
    sim = simulate_uniform([2000], n_sims=1, seed=4)
    f = trial_features(sim)
    sim = sim.assign(choice_L=(f.bottom_attr_diff > 0).astype(int).to_numpy(), rewarded=1)
    st = session_stats(sim).iloc[0]
    assert st.p_bottom_wins == 1 and st.p_choose_p_bottom == 1 and st.p_choose_p_top == 0
    assert st.frac_prob_top == pytest.approx(0.5, abs=0.03)
    assert abs(st.autocorr_prob_top) < 0.06 and abs(st.corr_top_conflict) < 0.06


@pytest.mark.skipif(not (REPO / 'config.local.toml').exists(), reason='no local data')
def test_real_data_session_stats():
    from monkey_reanalysis.data import load_trials
    from monkey_reanalysis.replication import session_info
    st = session_stats(load_trials(), info=session_info())
    assert len(st) == 54 and st.n_trials.sum() == 12540
    assert st.stimset.notna().all()
    assert st.frac_prob_top.between(0.3, 0.7).all()            # layout roughly balanced in every session
    f = trial_features(load_trials())
    assert np.allclose(f.dEV, f.pbar * f.dm + f.mbar * f.dp, atol=1e-6)
    assert (f.groupby(['monkey', 'session']).juice_cum.first() == 0).all()
