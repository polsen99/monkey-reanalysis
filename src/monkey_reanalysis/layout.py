"""Part 2: the top/bottom cue-layout effect (prob_top) and reaction times.

Layout: on every trial each option shows a magnitude cue and a probability cue, one above the other.
prob_top = True: probability on top, magnitude on the bottom row (and vice versa). Randomised trial to trial.

Layout-weight model (linear m, p; "EV flavour" of the additive model, with a separate weight per attribute x row):
    logit P(L) = w_m_bot dm [m on bottom] + w_m_top dm [m on top] + w_p_bot dp [p on bottom] + w_p_top dp [p on top]
No position effect  <=>  w_m_bot = w_m_top and w_p_bot = w_p_top.
Bottom index BI = log( (w_m_bot + w_p_bot) / (w_m_top + w_p_top) ): 0 = no position effect, log 2 = bottom cue
weighted twice as much as the top cue. top_share = top / (top + bottom) weight: 0.5 = no position effect,
1/3 = bottom weighted 2x; stays defined when a weight is <= 0 (e.g. small RT bins), so it is used for plots.
"""
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, log_expit

from monkey_reanalysis.fit import make_folds
from monkey_reanalysis.models import u, w
from monkey_reanalysis.stimstats import KEY, trial_features

LAYOUT_W = ['w_m_bot', 'w_m_top', 'w_p_bot', 'w_p_top']
RT_RANGE = (200, 2000)    # ms; RT analyses drop the 0.3% of trials outside (anticipations, timeouts)


# --------------------------------------------------------------------------------------------- features
def layout_features(df: pd.DataFrame, n_rt_bins: int = 4) -> pd.DataFrame:
    """trial_features + layout and RT columns.

    m_bottom          : magnitude cue on the bottom row (= prob_top)
    chose_bottom_better / chose_p_better : on conflict trials only (else NaN): chose the option better on the
                        bottom-row attribute / on probability
    rt_ok             : RT within RT_RANGE
    log_rt, z_log_rt  : log RT and its within-session z-score (removes session-level speed differences)
    rt_bin            : within-session RT quantile bin 0..n_rt_bins-1 (rt_ok trials only, else -1)
    rt_half           : within-session median split, 0 = fast half, 1 = slow half (rt_ok trials only, else -1)
    trial_third       : 0, 1, 2 = early / middle / late third of the session
    """
    f = trial_features(df)
    f['m_bottom'] = f.prob_top.astype(bool)
    chose_L = f.choice_L.to_numpy() == 1
    conf = f.conflict.to_numpy()
    f['chose_bottom_better'] = np.where(conf, (chose_L == (f.bottom_attr_diff > 0)).astype(float), np.nan)
    f['chose_p_better'] = np.where(conf, (chose_L == (f.dp > 0)).astype(float), np.nan)
    if 'rt' in f:
        f['rt_ok'] = f.rt.between(*RT_RANGE)
        f['log_rt'] = np.log(f.rt.clip(lower=1))
        g = f[f.rt_ok].groupby(KEY).log_rt
        f['z_log_rt'] = np.nan
        f.loc[f.rt_ok, 'z_log_rt'] = (f.loc[f.rt_ok, 'log_rt'] - g.transform('mean')) / g.transform('std')
        f['rt_bin'] = -1
        f.loc[f.rt_ok, 'rt_bin'] = g.transform(lambda x: pd.qcut(x.rank(method='first'), n_rt_bins, labels=False))
        f['rt_bin'] = f.rt_bin.astype(int)
        f['rt_half'] = -1
        f.loc[f.rt_ok, 'rt_half'] = g.transform(lambda x: pd.qcut(x.rank(method='first'), 2, labels=False))
        f['rt_half'] = f.rt_half.astype(int)
    n = f.groupby(KEY).trial_idx.transform('size')
    f['trial_third'] = np.minimum((3 * f.trial_idx // n).astype(int), 2)
    return f


# --------------------------------------------------------------------------------------------- logistic fits
def fit_logit(X: np.ndarray, y: np.ndarray, l2: float = 1e-6):
    """Maximum-likelihood logistic regression (no implicit intercept). Tiny ridge l2 keeps rare separable
    subsets finite. Returns (coef, se, nll); se from the inverse Hessian (Fisher information)."""
    X, y = np.asarray(X, float), np.asarray(y, float)

    def f(b):
        z = X @ b
        nll = -np.sum(y * log_expit(z) + (1 - y) * log_expit(-z)) + l2 * b @ b
        return nll, X.T @ (expit(z) - y) + 2 * l2 * b

    res = minimize(f, np.zeros(X.shape[1]), jac=True, method='BFGS')
    p = expit(X @ res.x)
    H = X.T @ (X * (p * (1 - p))[:, None]) + 2 * l2 * np.eye(X.shape[1])
    se = np.sqrt(np.diag(np.linalg.pinv(H)))
    return res.x, se, float(res.fun)


def layout_design(f: pd.DataFrame, intercepts: str = 'none', dm=None, dp=None) -> pd.DataFrame:
    """Design matrix of the layout-weight model.

    intercepts : 'none' (default), 'session' (one side-bias intercept per session) or 'single'
    dm, dp     : optional replacements for f.dm, f.dp (e.g. differences of fitted u(m), w(p) for curvature)
    """
    dm = f.dm.to_numpy() if dm is None else np.asarray(dm)
    dp = f.dp.to_numpy() if dp is None else np.asarray(dp)
    mb = f.m_bottom.to_numpy(float)
    X = pd.DataFrame({'w_m_bot': dm * mb, 'w_m_top': dm * (1 - mb),
                      'w_p_bot': dp * (1 - mb), 'w_p_top': dp * mb}, index=f.index)
    if intercepts == 'session':
        sess = f.monkey.astype(str) + '_' + f.session.astype(str)
        X = X.join(pd.get_dummies(sess, prefix='b0', dtype=float))
    elif intercepts == 'single':
        X['b0'] = 1.0
    return X


def _summarise(coef, se, names, nll, n):
    out = dict(zip(names, coef)) | {f'se_{k}': s for k, s in zip(names, se)} | {'nll': nll, 'n': n}
    bot, top = out['w_m_bot'] + out['w_p_bot'], out['w_m_top'] + out['w_p_top']
    out['BI'] = np.log(bot / top) if bot > 0 and top > 0 else np.nan
    out['top_share'] = top / (top + bot)
    out['ratio_m'] = out['w_m_bot'] / out['w_m_top']      # magnitude weight, bottom vs top
    out['ratio_p'] = out['w_p_bot'] / out['w_p_top']
    return {k: v for k, v in out.items() if not k.startswith(('b0', 'se_b0'))}


def fit_layout(f: pd.DataFrame, by=('monkey',), intercepts: str = 'none', dm=None, dp=None) -> pd.DataFrame:
    """Fit the layout-weight model separately for each group in `by` (pooled over sessions within a group).
    Use by=('monkey', 'session') for per-session fits."""
    rows = []
    by = list(by)
    for key, g in f.groupby(by):
        key = key if isinstance(key, tuple) else (key,)
        X = layout_design(g, intercepts,
                          None if dm is None else np.asarray(dm)[f.index.get_indexer(g.index)],
                          None if dp is None else np.asarray(dp)[f.index.get_indexer(g.index)])
        coef, se, nll = fit_logit(X.to_numpy(), g.choice_L.to_numpy())
        rows.append(dict(zip(by, key)) | _summarise(coef, se, list(X.columns), nll, len(g)))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------------- RT
def rt_regression(f: pd.DataFrame) -> pd.DataFrame:
    """Per session, OLS of z(log RT) on |Δ bottom attribute| and |Δ top attribute| (rt_ok trials).
    Negative coefficient = larger differences in that row speed the choice up."""
    rows = []
    for (m, s), g in f[f.rt_ok].groupby(KEY):
        X = np.column_stack([np.ones(len(g)), g.bottom_attr_diff.abs(), g.top_attr_diff.abs()])
        b, *_ = np.linalg.lstsq(X, g.z_log_rt.to_numpy(), rcond=None)
        rows.append({'monkey': m, 'session': s, 'b_abs_bottom': b[1], 'b_abs_top': b[2]})
    return pd.DataFrame(rows)


def simulate_ddm(trials: pd.DataFrame, v_bot: float, v_top: float, top_onset: float = 0.0, bound: float = 0.6,
                 sigma: float = 1.0, t_nd: float = 0.3, dt: float = 0.002, max_t: float = 1.7, seed: int = 0):
    """Drift-diffusion choices and RTs for the trials in f (illustration of what each account predicts).

    drift(t) = v_bot * Δbottom + v_top * Δtop * [t >= top_onset]   (Δ in cue units, positive favours left)
    Fixed weighting: top_onset = 0. "Bottom first" (satisficing-like): top attribute enters only after top_onset s.
    Bounds ±bound, start 0; RT = decision time + t_nd. Trials unfinished at max_t choose by the sign of x.
    trials: raw trials (load_trials columns). Returns them (sorted like trial_features) with choice_L and rt (ms)
    replaced by simulated values; rewarded is left as is (not used by the RT/choice analyses).
    """
    rng = np.random.default_rng(seed)
    f = trial_features(trials)
    db, dtp = f.bottom_attr_diff.to_numpy(), f.top_attr_diff.to_numpy()
    n = len(f)
    x = np.zeros(n)
    t_dec = np.full(n, np.nan)
    for i in range(int(max_t / dt)):
        t = i * dt
        live = np.isnan(t_dec)
        if not live.any():
            break
        drift = v_bot * db[live] + (v_top * dtp[live] if t >= top_onset else 0.0)
        x[live] += drift * dt + sigma * np.sqrt(dt) * rng.standard_normal(live.sum())
        hit = live.copy()
        hit[live] = np.abs(x[live]) >= bound
        t_dec[hit] = t + dt
    t_dec[np.isnan(t_dec)] = max_t
    out = f[list(trials.columns)].copy()
    out['choice_L'] = (x > 0).astype(int)
    out['rt'] = (t_dec + t_nd) * 1000
    return out


# --------------------------------------------------------------------------------------------- part 1 revisited
def _sv_parts(params, model, mL, pL, mR, pR, mb):
    """Logit of P(left) for the CV model set. mb = magnitude-on-bottom indicator (float)."""
    if model == 'add_EV':
        wm, wp = params
        return wm * (mL - mR) + wp * (pL - pR)
    if model == 'add_EV_layout':
        wmb, wmt, wpb, wpt = params
        return (wmb * mb + wmt * (1 - mb)) * (mL - mR) + (wpb * (1 - mb) + wpt * mb) * (pL - pR)
    if model == 'mult_EV':
        (th,) = params
        return th * (mL * pL - mR * pR)
    if model == 'mult_EV_layout':
        thb, tht = params          # layout can only rescale ΔEV (m-bottom vs p-bottom)
        return (thb * mb + tht * (1 - mb)) * (mL * pL - mR * pR)
    if model == 'add_SU':
        wm, wp, rho, gam = params
        return wm * (u(mL, rho) - u(mR, rho)) + wp * (w(pL, gam) - w(pR, gam))
    if model == 'add_SU_layout':
        wmb, wmt, wpb, wpt, rho, gam = params
        return ((wmb * mb + wmt * (1 - mb)) * (u(mL, rho) - u(mR, rho))
                + (wpb * (1 - mb) + wpt * mb) * (w(pL, gam) - w(pR, gam)))
    if model == 'mult_SU':
        th, al, gam = params
        return th * (u(mL, al) * w(pL, gam) - u(mR, al) * w(pR, gam))
    if model == 'mult_SU_layout':
        th, alb, alt, gab, gat = params   # curvature of each attribute may depend on its row
        al = alb * mb + alt * (1 - mb)    # alpha when m is on bottom / top
        ga = gab * (1 - mb) + gat * mb    # gamma when p is on bottom / top
        return th * (u(mL, al) * w(pL, ga) - u(mR, al) * w(pR, ga))
    raise ValueError(model)


W_B, C_B = (0.0, 100.0), (0.1, 3.0)        # weights >= 0 as in part 1; curvature = part-1 wide bounds
CV_MODELS = {
    'add_EV': [W_B] * 2, 'add_EV_layout': [W_B] * 4,
    'mult_EV': [(0.1, 100.0)], 'mult_EV_layout': [(0.1, 100.0)] * 2,
    'add_SU': [W_B] * 2 + [C_B] * 2, 'add_SU_layout': [W_B] * 4 + [C_B] * 2,
    'mult_SU': [(0.1, 100.0)] + [C_B] * 2, 'mult_SU_layout': [(0.1, 100.0)] + [C_B] * 4,
}


def _nll(params, model, arrs, y):
    z = _sv_parts(params, model, *arrs)
    return -np.sum(y * z - np.logaddexp(0, z))


def fit_cv_model(model, arrs, y, n_random=5, seed=0):
    """Multistart L-BFGS-B fit; start 0 = weights 5, curvature 1; then n_random uniform starts."""
    bounds = CV_MODELS[model]
    rng = np.random.default_rng(seed)
    starts = [np.array([1.0 if b == C_B else 5.0 for b in bounds])]
    starts += [np.array([rng.uniform(lo, min(hi, 20.0)) for lo, hi in bounds]) for _ in range(n_random)]
    best = None
    for x0 in starts:
        r = minimize(_nll, x0, args=(model, arrs, y), method='L-BFGS-B', bounds=bounds)
        if best is None or r.fun < best.fun:
            best = r
    return best


def cv_layout_models(trials: pd.DataFrame, k: int = 5, fold_seed: int = 0, n_random: int = 5, seed: int = 0,
                     models=None) -> pd.DataFrame:
    """k-fold CV-NLL per session for CV_MODELS, using part 1's make_folds (same folds for every model).
    No intercept in any model (as in part 1). One row per (session, model, fold)."""
    models = list(CV_MODELS) if models is None else models
    f = trial_features(trials)
    rows = []
    for (m, s), g in f.groupby(KEY):
        g = g.reset_index(drop=True)
        folds = make_folds(g, k=k, seed=fold_seed)
        arrs_all = (g.mag_L.to_numpy(), g.prob_L.to_numpy(), g.mag_R.to_numpy(), g.prob_R.to_numpy(),
                    g.prob_top.to_numpy(float))
        y_all = g.choice_L.to_numpy(float)
        for fold in range(k):
            tr, te = folds != fold, folds == fold
            for model in models:
                r = fit_cv_model(model, tuple(a[tr] for a in arrs_all), y_all[tr], n_random, seed)
                rows.append({'monkey': m, 'session': s, 'model': model, 'fold': fold, 'n_test': int(te.sum()),
                             'test_nll': _nll(r.x, model, tuple(a[te] for a in arrs_all), y_all[te]),
                             'train_nll': r.fun, 'k_params': len(r.x)})
    return pd.DataFrame(rows)
