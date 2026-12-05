"""Part 2, step 0: descriptive stimulus statistics per session (no model fitting).

Question: can within-session flexibility hypotheses (satiation, trial layout, early-session stats) be tested in
this dataset at all? These functions describe what the monkeys were shown, per session, and a uniform-grid null.

Notation (paper symbols): dm = m_L - m_R, dp = p_L - p_R, dEV = m_L p_L - m_R p_R,
pbar = (p_L + p_R)/2, mbar = (m_L + m_R)/2. Identity: dEV = pbar * dm + mbar * dp.
"""
import numpy as np
import pandas as pd
from scipy import stats

from monkey_reanalysis.data import diagnostic_trials
from monkey_reanalysis.replication import MAG_LEVELS, PROB_LEVELS

CUES = ['mag_L', 'prob_L', 'mag_R', 'prob_R']
KEY = ['monkey', 'session']


def trial_features(df: pd.DataFrame) -> pd.DataFrame:
    """Copy of df with per-trial features added.

    Cue values are rounded to 2 dp first (raw levels carry float noise like 0.5499999, which would turn
    real ties into tiny nonzero differences). Rows are sorted by (monkey, session, trial).

    Added columns
        dm, dp, dEV, pbar, mbar
        conflict  : dm * dp < 0 (one option better in m, the other in p; carries weight-ratio information)
        tie_m, tie_p : dm == 0, dp == 0;  identical : both
        trial_idx : 0-based position within the session
        if prob_top is present (cue layout: True = probability cue on top, magnitude on bottom):
        bottom_attr_diff, top_attr_diff : dm or dp, whichever attribute was on the bottom / top row
        if choice_L and rewarded are present:
        m_chosen  : magnitude of the chosen option
        juice_cum : juice received BEFORE this trial = sum over s < t of m_chosen_s * rewarded_s
                    (excludes the current trial, so it can't leak the current choice or outcome)
    """
    out = df.sort_values(KEY + ['trial']).reset_index(drop=True).copy()
    out[CUES] = out[CUES].round(2)
    mL, pL, mR, pR = (out[c].to_numpy() for c in CUES)
    out['dm'] = (mL - mR).round(6)
    out['dp'] = (pL - pR).round(6)
    out['dEV'] = (mL * pL - mR * pR).round(6)
    out['pbar'] = (pL + pR) / 2
    out['mbar'] = (mL + mR) / 2
    out['conflict'] = out.dm * out.dp < 0
    out['tie_m'] = out.dm == 0
    out['tie_p'] = out.dp == 0
    out['identical'] = out.tie_m & out.tie_p
    out['trial_idx'] = out.groupby(KEY).cumcount()
    if 'prob_top' in out:
        top = out.prob_top.to_numpy(bool)
        out['top_attr_diff'] = np.where(top, out.dp, out.dm)
        out['bottom_attr_diff'] = np.where(top, out.dm, out.dp)
    if {'choice_L', 'rewarded'} <= set(out.columns):
        out['m_chosen'] = np.where(out.choice_L == 1, mL, mR)
        juice = out.m_chosen * out.rewarded
        out['juice_cum'] = juice.groupby([out.monkey, out.session]).cumsum() - juice
    return out


def _r2(y, X, intercept):
    """R^2 of OLS y ~ X. Without intercept: uncentered R^2 = 1 - SSR / sum(y^2) (the usual convention)."""
    if intercept:
        X = np.column_stack([np.ones(len(y)), X])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    ssr = np.sum((y - X @ beta) ** 2)
    sst = np.sum((y - y.mean()) ** 2) if intercept else np.sum(y ** 2)
    return 1 - ssr / sst


def _corr(a, b):
    return np.corrcoef(a, b)[0, 1] if np.std(a) > 0 and np.std(b) > 0 else np.nan


def _cell(m, p) -> np.ndarray:
    """(m, p) cue values (rounded to 2 dp) -> cell index 0..24, m-major (index = 5 * m_level + p_level)."""
    mi, pi = np.searchsorted(MAG_LEVELS.round(2), m), np.searchsorted(PROB_LEVELS.round(2), p)
    assert np.allclose(MAG_LEVELS[mi], m, atol=1e-6) and np.allclose(PROB_LEVELS[pi], p, atol=1e-6), 'off-grid cue'
    return mi * 5 + pi


def _option_chi2_p(mL, pL, mR, pR):
    """p-value of a chi-square test that the 25 (m, p) cells are equally frequent, pooling L and R options."""
    cells = np.concatenate([_cell(mL, pL), _cell(mR, pR)])
    return stats.chisquare(np.bincount(cells, minlength=25)).pvalue


def _stimulus_stats(f: pd.DataFrame) -> dict:
    """Stimulus statistics for one session's trial_features rows (items 1-3 of the step-0 spec)."""
    dm, dp, dEV = f.dm.to_numpy(), f.dp.to_numpy(), f.dEV.to_numpy()
    X = np.column_stack([dm, dp])
    r2_dev = _r2(dEV, X, intercept=True)
    # VIF of dEV in the 3-term design (dm, dp, dEV): how much ω_mult's variance is inflated by collinearity
    return {
        'n_trials': len(f),
        'n_conflict': int(f.conflict.sum()),
        'frac_conflict': f.conflict.mean(),
        'n_tie_m': int(f.tie_m.sum()),
        'n_tie_p': int(f.tie_p.sum()),
        'n_identical': int(f.identical.sum()),
        'n_diagnostic': int(diagnostic_trials(f).sum()),
        # pair statistics
        'corr_dm_dp': _corr(dm, dp),
        'sd_ratio_dm_dp': dm.std() / dp.std(),   # m and p grid ranges are both 0.8, so range-scaling changes nothing
        'corr_m_p_within': _corr(np.r_[f.mag_L, f.mag_R], np.r_[f.prob_L, f.prob_R]),
        'mean_abs_dm': np.abs(dm).mean(),
        'mean_abs_dp': np.abs(dp).mean(),
        'option_chi2_p': _option_chi2_p(f.mag_L, f.prob_L, f.mag_R, f.prob_R),
        # identifiability of ω_mult
        'sd_pbar': f.pbar.std(ddof=0),
        'sd_mbar': f.mbar.std(ddof=0),
        'r2_dEV_noint': _r2(dEV, X, intercept=False),
        'r2_dEV_int': r2_dev,
        'vif_dEV': 1 / (1 - r2_dev),
    }


def _juice_stats(f: pd.DataFrame) -> dict:
    """Satiation vs time: is cumulative juice separable from trial number? (item 4)"""
    if 'juice_cum' not in f:
        return {'corr_trial_juice': np.nan, 'resid_sd_juice': np.nan, 'resid_frac_juice': np.nan}
    t, j = f.trial_idx.to_numpy(float), f.juice_cum.to_numpy(float)
    slope, icpt = np.polyfit(t, j, 1)
    resid = j - (slope * t + icpt)
    return {'corr_trial_juice': _corr(t, j),
            'resid_sd_juice': resid.std(),                                   # juice units (summed magnitude)
            'resid_frac_juice': resid.std() / j.std() if j.std() > 0 else np.nan}   # = sqrt(1 - r^2)


def _layout_stats(f: pd.DataFrame) -> dict:
    """Cue layout (prob_top). Randomisation checks + model-free choice summaries on conflict trials.

    frac_prob_top      : share of trials with the probability cue on top (design: ~0.5)
    autocorr_prob_top  : lag-1 autocorrelation of the layout (trial-to-trial randomisation -> ~0)
    corr_top_conflict  : does layout co-vary with trial type? (should be ~0 if layout is independent of the pair)
    Choice summaries (conflict trials only, so the two attributes point to different options; need choice_L):
    p_bottom_wins      : P(chose the option that is better on the BOTTOM cue). 0.5 = no position effect,
                         since each attribute is on the bottom half the time
    p_choose_p_top / p_choose_p_bottom : P(chose the higher-probability option) when prob is on top / bottom
    """
    nan = {k: np.nan for k in ('frac_prob_top', 'autocorr_prob_top', 'corr_top_conflict',
                               'p_bottom_wins', 'p_choose_p_top', 'p_choose_p_bottom')}
    if 'prob_top' not in f:
        return nan
    top = f.prob_top.to_numpy(float)
    out = nan | {'frac_prob_top': top.mean(), 'autocorr_prob_top': _corr(top[:-1], top[1:]),
                 'corr_top_conflict': _corr(top, f.conflict.to_numpy(float))}
    if 'choice_L' in f:
        c = f[f.conflict]
        chose_L = c.choice_L.to_numpy() == 1
        chose_bottom_better = chose_L == (c.bottom_attr_diff.to_numpy() > 0)
        chose_p_better = chose_L == (c.dp.to_numpy() > 0)
        ptop = c.prob_top.to_numpy(bool)
        out |= {'p_bottom_wins': chose_bottom_better.mean(),
                'p_choose_p_top': chose_p_better[ptop].mean() if ptop.any() else np.nan,
                'p_choose_p_bottom': chose_p_better[~ptop].mean() if (~ptop).any() else np.nan}
    return out


def session_stats(df: pd.DataFrame, first_n: int | None = None, info: pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per (monkey, session) of step-0 statistics.

    df      : trials (load_trials() output, or simulated trials without choice_L / rewarded -> juice stats NaN)
    first_n : restrict to the first N trials of each session (juice_cum is cumulative, so unaffected by the cut)
    info    : optional replication.session_info() table; merged in (stimset, day, day1 flag, order)
    """
    f = trial_features(df)
    if first_n is not None:
        f = f[f.trial_idx < first_n]
    rows = [{'monkey': m, 'session': s, **_stimulus_stats(g), **_layout_stats(g), **_juice_stats(g)} for (m, s), g in f.groupby(KEY)]
    out = pd.DataFrame(rows)
    if first_n is not None:
        out['first_n'] = first_n
    if info is not None:
        out = out.merge(info, on=KEY, how='left', validate='one_to_one')
        out['day1'] = out.day == 1
    return out


def simulate_uniform(n_trials, n_sims: int = 200, seed: int = 0) -> pd.DataFrame:
    """Null sessions: each option drawn independently and uniformly from the 25 (m, p) cells.

    n_trials : session lengths (e.g. the real sessions' n_trials); n_sims sessions are simulated per entry,
               so the null has the same trial counts as the data (sampling noise matters at ~230 trials).
    Returns trials with columns monkey='sim', session (0..), trial, mag_L, prob_L, mag_R, prob_R, prob_top.
    Identical L/R options are allowed (expected 1/25 = 4% of trials). Layout prob_top is a fair coin per trial.
    """
    rng = np.random.default_rng(seed)
    lengths = np.repeat(np.asarray(n_trials, int), n_sims)
    sess = np.repeat(np.arange(len(lengths)), lengths)
    n = lengths.sum()
    return pd.DataFrame({
        'monkey': 'sim', 'session': sess,
        'trial': np.concatenate([np.arange(k) for k in lengths]),
        'mag_L': rng.choice(MAG_LEVELS, n), 'prob_L': rng.choice(PROB_LEVELS, n),
        'mag_R': rng.choice(MAG_LEVELS, n), 'prob_R': rng.choice(PROB_LEVELS, n),
        'prob_top': rng.random(n) < 0.5,
    })


def pair_table(df: pd.DataFrame) -> pd.DataFrame:
    """Counts of each ordered (left cell, right cell) pair: 25 x 25 table, rows = left option, cols = right option.

    Cells are labelled (m, p). Under independent uniform sampling every entry is expected n / 625.
    """
    f = trial_features(df)
    left, right = _cell(f.mag_L, f.prob_L), _cell(f.mag_R, f.prob_R)
    tab = np.bincount(left * 25 + right, minlength=625).reshape(25, 25)
    full = pd.MultiIndex.from_product([MAG_LEVELS.round(2), PROB_LEVELS.round(2)], names=['m', 'p'])
    return pd.DataFrame(tab, index=full, columns=full)


def uniformity_tests(df: pd.DataFrame) -> pd.DataFrame:
    """Chi-square tests of the uniform-independent sampling assumption, per monkey (pooled over sessions).

    options     : the 25 (m, p) cells equally frequent (L and R options pooled, 2n draws)
    pairs       : the 625 ordered pairs equally frequent
    independence: left cell independent of right cell (25 x 25 contingency test)
    """
    rows = []
    for mk, g in df.groupby('monkey'):
        tab = pair_table(g).to_numpy()
        opts = tab.sum(0) + tab.sum(1)
        rows.append({'monkey': mk, 'n_trials': int(tab.sum()),
                     'options_p': stats.chisquare(opts).pvalue,
                     'pairs_p': stats.chisquare(tab.ravel()).pvalue,
                     'independence_p': stats.chi2_contingency(tab).pvalue,
                     'n_pairs_unseen': int((tab == 0).sum())})
    return pd.DataFrame(rows)
