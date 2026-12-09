"""Part 2: does chance in a session's first trials shape the attribute weighting for the rest of the session?

Each session is split into its first n trials ("early") and the remaining trials ("later"); no overlap.
Early measures (per session, from the first n trials):
    rel_clarity : mean |dm| - mean |dp|  (> 0: magnitudes happened to differ more than probabilities)
    mean_m      : mean magnitude shown (both options)
    mean_p      : mean probability shown (both options)
    credit_m    : reward luck for following magnitude vs probability, on early conflict trials:
                  mean of (rewarded - p_chosen) * (+1 if the magnitude-better option was chosen, -1 if the
                  probability-better one). > 0: following magnitude paid off more than expected (or following
                  probability paid off less). NaN if there were no early conflict trials.
The first three are stimuli only, so fully randomised. credit_m uses reward given the choice (random), but which
attribute was followed depends on the monkey.
Later outcome: magnitude share = (w_m_bot + w_m_top) / (sum of the 4 layout weights), from the layout-weight model
fitted on the later trials. 0.5 = magnitude and probability weighted equally.
"""
import numpy as np
import pandas as pd

from monkey_reanalysis.layout import LAYOUT_W, fit_layout
from monkey_reanalysis.stimstats import KEY

EARLY = ['rel_clarity', 'mean_m', 'mean_p', 'credit_m']


def early_measures(f: pd.DataFrame, n: int) -> pd.DataFrame:
    """Per-session early measures from trials with trial_idx < n (needs layout_features columns)."""
    e = f[f.trial_idx < n].copy()
    chose_L = e.choice_L.to_numpy() == 1
    e['p_chosen'] = np.where(chose_L, e.prob_L, e.prob_R)
    followed_m = chose_L == (e.dm > 0).to_numpy()
    e['credit'] = np.where(e.conflict, (e.rewarded - e.p_chosen) * np.where(followed_m, 1, -1), np.nan)
    e['m_shown'] = (e.mag_L + e.mag_R) / 2
    e['p_shown'] = (e.prob_L + e.prob_R) / 2
    e['adm'], e['adp'] = e.dm.abs(), e.dp.abs()
    g = e.groupby(KEY)
    out = pd.DataFrame({'rel_clarity': g.adm.mean() - g.adp.mean(), 'mean_m': g.m_shown.mean(),
                        'mean_p': g.p_shown.mean(), 'credit_m': g.credit.mean(),
                        'n_early_conflict': g.conflict.sum()})
    return out.reset_index()


def later_share(f: pd.DataFrame, n: int) -> pd.DataFrame:
    """Per-session layout-weight fit on trials with trial_idx >= n; returns weights and magnitude share."""
    w = fit_layout(f[f.trial_idx >= n], by=KEY)
    w['m_share'] = (w.w_m_bot + w.w_m_top) / w[LAYOUT_W].sum(axis=1)
    w['n_later'] = w['n']
    return w[KEY + LAYOUT_W + ['m_share', 'n_later']]


def early_vs_later(f: pd.DataFrame, ns=(20, 40, 60, 80)) -> pd.DataFrame:
    """One row per (session, n): early measures from the first n trials + magnitude share of the rest."""
    return pd.concat([early_measures(f, n).merge(later_share(f, n), on=KEY).assign(n=n) for n in ns],
                     ignore_index=True)
