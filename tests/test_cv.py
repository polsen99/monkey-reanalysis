"""Tests for diagnostic_trials, make_folds and cv_nhb_all. Synthetic trials only."""
import numpy as np
import pandas as pd
import pytest

from monkey_reanalysis.data import diagnostic_trials
from monkey_reanalysis.fit import cv_nhb_all, make_folds

MAGS = [0.15, 0.35, 0.55, 0.75, 0.95]
PROBS = [0.1, 0.3, 0.5, 0.7, 0.9]


def fake_session(n=230, seed=0, monkey='F', session=1):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        'monkey': monkey, 'session': session,
        'mag_L': rng.choice(MAGS, n), 'prob_L': rng.choice(PROBS, n),
        'mag_R': rng.choice(MAGS, n), 'prob_R': rng.choice(PROBS, n),
        'choice_L': rng.integers(0, 2, n),
    })


def test_diagnostic_hand_examples():
    df = pd.DataFrame({
        #          diagnostic         EV tie, add prefers L   both prefer L   float-noise tie
        'mag_L':  [0.95,              0.75,                   0.95,           0.5499999999999999],
        'prob_L': [0.1,               0.3,                    0.9,            0.5],
        'mag_R':  [0.35,              0.45,                   0.15,           0.55],
        'prob_R': [0.5,               0.5,                    0.1,            0.5],
    })
    # row 0: EV .095 < .175 (R) but m+p 1.05 > .85 (L) -> diagnostic
    # row 1: EV .225 = .225 tie -> not diagnostic; row 3: identical options -> not diagnostic
    assert diagnostic_trials(df).tolist() == [True, False, False, False]


@pytest.mark.parametrize('k', [2, 5, 10])
def test_folds_partition_and_balance(k):
    df = fake_session()
    folds = make_folds(df, k=k, seed=0)
    assert set(folds) == set(range(k))                      # every trial in exactly one fold 0..k-1
    sizes = np.bincount(folds, minlength=k)
    assert sizes.sum() == len(df) and sizes.max() - sizes.min() <= 1
    diag_per_fold = np.bincount(folds[diagnostic_trials(df).to_numpy()], minlength=k)
    assert diag_per_fold.max() - diag_per_fold.min() <= 1  # stratified


def test_folds_reproducible_and_seed_dependent():
    df = fake_session()
    assert np.array_equal(make_folds(df, seed=0), make_folds(df, seed=0))
    assert not np.array_equal(make_folds(df, seed=0), make_folds(df, seed=1))


def test_cv_each_trial_held_out_once_same_folds_for_all_models():
    trials = pd.concat([fake_session(60, 0, 'F', 1), fake_session(50, 1, 'M', 2)], ignore_index=True)
    models = [('additive', 'EV'), ('multiplicative', 'EV')]
    cv = cv_nhb_all(trials, k=5, n_random=0, models=models)
    assert len(cv) == 2 * len(models) * 5
    n_session = trials.groupby(['monkey', 'session']).size().rename('n_session').reset_index()
    cv = cv.merge(n_session, on=['monkey', 'session'])
    # each trial held out exactly once per model: test sizes over folds sum to the session size
    held_out = cv.groupby(['monkey', 'session', 'structure', 'flavour']).agg(n_test=('n_test', 'sum'), n_session=('n_session', 'first'))
    assert (held_out.n_test == held_out.n_session).all()
    assert (cv.n_train + cv.n_test == cv.n_session).all()   # train and test are complementary
    # same folds for every model: identical (fold -> n_test, n_test_diag) within a session
    fold_sig = cv.pivot_table(index=['monkey', 'session', 'fold'], columns='structure', values=['n_test', 'n_test_diag'])
    assert (fold_sig.xs('additive', axis=1, level=1) == fold_sig.xs('multiplicative', axis=1, level=1)).all().all()
    assert np.isfinite(cv.test_nll).all() and (cv.test_nll > 0).all()
