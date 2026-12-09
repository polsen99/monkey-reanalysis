"""Part 2: discriminability. Does an attribute's weight depend on how clearly the options differ on this trial?

Fixed weights already make a bigger difference pull harder (w * d), and a fixed curved value function can make
some differences count more than proportionally. Neither can make the weight on dp depend on |dm|. So the test is
cross-attribute: the layout-weight model plus two interaction terms,

    logit P(L) = [4 layout weights, as in layout.py] + c_p * dp * (|dm| - mean|dm|) + c_m * dm * (|dp| - mean|dp|)

|dm|, |dp| are centred within session, so the layout weights are the weights at an average-clarity trial.
c_p < 0: probability counts less when magnitude clearly differs (and c_m < 0 the other way round).
Over the full |dm| range (0 to 0.8) the weight on dp changes by 0.8 * c_p.
"""
import numpy as np
import pandas as pd
from scipy.special import expit

from monkey_reanalysis.layout import LAYOUT_W, _sv_parts, fit_cv_model, fit_logit, layout_design
from monkey_reanalysis.stimstats import KEY

CROSS = ['c_p', 'c_m']


def cross_design(f: pd.DataFrame) -> pd.DataFrame:
    """Layout-weight design plus the two cross-attribute columns (needs layout_features columns)."""
    X = layout_design(f)
    adm, adp = f.dm.abs(), f.dp.abs()
    keys = [f[k] for k in KEY]
    X['c_p'] = f.dp * (adm - adm.groupby(keys).transform('mean'))
    X['c_m'] = f.dm * (adp - adp.groupby(keys).transform('mean'))
    return X


def fit_cross(f: pd.DataFrame, by=('monkey',)) -> pd.DataFrame:
    """Fit layout weights + cross terms per group in `by` (pooled over sessions within a group)."""
    rows, by = [], list(by)
    for key, g in f.groupby(by):
        key = key if isinstance(key, tuple) else (key,)
        X = cross_design(g)
        coef, se, nll = fit_logit(X.to_numpy(), g.choice_L.to_numpy())
        rows.append(dict(zip(by, key)) | dict(zip(X.columns, coef)) | {f'se_{k}': s for k, s in zip(X.columns, se)}
                    | {'nll': nll, 'n': len(g)})
    return pd.DataFrame(rows)


def boot_sessions(f: pd.DataFrame, fn, n_boot: int = 1000, seed: int = 0) -> list:
    """Session bootstrap within one monkey: resample whole sessions with replacement, apply fn to each resample.
    Resampled copies of a session get distinct session labels (so per-session centring stays per copy)."""
    rng = np.random.default_rng(seed)
    groups = [g for _, g in f.groupby('session')]
    out = []
    for _ in range(n_boot):
        pick = rng.integers(len(groups), size=len(groups))
        out.append(fn(pd.concat([groups[i].assign(session=j) for j, i in enumerate(pick)], ignore_index=True)))
    return out


# --------------------------------------------------------------------------------------------- plot helpers
def p_left_layout(f: pd.DataFrame) -> np.ndarray:
    """In-sample P(L) from the fixed-weight linear layout model, fitted pooled per monkey."""
    out = np.empty(len(f))
    for _, g in f.groupby('monkey'):
        X = layout_design(g).to_numpy()
        coef, _, _ = fit_logit(X, g.choice_L.to_numpy())
        out[f.index.get_indexer(g.index)] = expit(X @ coef)
    return out


def p_left_su_layout(f: pd.DataFrame, n_random: int = 5, seed: int = 0) -> np.ndarray:
    """In-sample P(L) from the fixed-weight additive SU layout model (curved u(m), w(p); nb07's add_SU_layout),
    fitted pooled per monkey."""
    out = np.empty(len(f))
    for _, g in f.groupby('monkey'):
        arrs = (g.mag_L.to_numpy(), g.prob_L.to_numpy(), g.mag_R.to_numpy(), g.prob_R.to_numpy(),
                g.prob_top.to_numpy(float))
        r = fit_cv_model('add_SU_layout', arrs, g.choice_L.to_numpy(float), n_random, seed)
        out[f.index.get_indexer(g.index)] = expit(_sv_parts(r.x, 'add_SU_layout', *arrs))
    return out


def binned_m_better(f: pd.DataFrame, pred: dict, n_boot: int = 1000, seed: int = 0) -> pd.DataFrame:
    """Conflict trials of one monkey, binned by x = |dm| - |dp| (steps of 0.2).
    Returns per bin: observed P(chose magnitude-better), session-bootstrap 95% CI, n trials, and the mean predicted
    P(chose magnitude-better) for each model in `pred` (name -> P(L) array aligned with f)."""
    c = f[f.conflict].copy()
    c['x'] = (c.dm.abs() - c.dp.abs()).round(1)
    m_left = (c.dm > 0).to_numpy()
    c['y'] = (c.choice_L.to_numpy() == 1) == m_left
    for name, pl in pred.items():
        pl = np.asarray(pl)[f.index.get_indexer(c.index)]
        c[name] = np.where(m_left, pl, 1 - pl)
    out = c.groupby('x').agg(p=('y', 'mean'), n=('y', 'size'), **{k: (k, 'mean') for k in pred})
    # session bootstrap of the pooled proportion per bin
    tab = c.groupby(['session', 'x']).y.agg(['sum', 'size']).unstack(fill_value=0)
    s, n = tab['sum'].to_numpy(), tab['size'].to_numpy()
    rng = np.random.default_rng(seed)
    idx = rng.integers(len(s), size=(n_boot, len(s)))
    boot = s[idx].sum(1) / np.maximum(n[idx].sum(1), 1)
    out['lo'], out['hi'] = np.percentile(boot, [2.5, 97.5], axis=0)
    return out
