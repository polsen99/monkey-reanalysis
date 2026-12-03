import numpy as np
from scipy.optimize import minimize

from monkey_reanalysis.data import diagnostic_trials
from monkey_reanalysis.models import HYBRID_PARAMS, NHB_MODELS, beta_mult_scaled, nll_pt1, session_arrays

BOUNDS_PT1 = [(0.1, 1), (0.1, 1), (0.1, 10)]     # (alpha, gamma, theta), authors' fit_ProspectTheory1.m
BOUNDS_PT1_HIGH_THETA = [(0.1, 1), (0.1, 1), (0.1, 100)]   # theta cap 10 -> 100
BOUNDS_PT2_ASIS =[(0.1, 1), (0.1, 1), (0.1, 10), (0.1, 1)]
BOUNDS_PT2_FIXED = [(0.1, 1), (0.1, 1), (0.1, 10), (0.0, 1)]
BOUNDS_PT2_FIXED_HIGH_THETA = [(0.1, 1), (0.1, 1), (0.1, 100), (0.0, 1)]   # theta cap 10 -> 100
START_AUTHORS = (1.0, 1.0, 10.0)                  # auxStruct.alpha/gamma/theta
START_PT2 = (1.0, 1.0, 10.0, 0.0)
# (alpha, gamma, theta, delta, zeta); authors' fit_ProspectTheory3.m bounds
BOUNDS_PT3_ASIS = [(0.1, 1), (0.1, 1), (0.1, 10), (0.1, 1), (-0.1, 0.1)]
BOUNDS_PT3_FIXED = [(0.1, 1), (0.1, 1), (0.1, 10), (0.0, 1), (-1, 1)]
BOUNDS_PT3_FIXED_HIGH_THETA = [(0.1, 1), (0.1, 1), (0.1, 100), (0.0, 1), (-1, 1)]   # theta cap 10 -> 100
START_PT3 = (1.0, 1.0, 10.0, 0.0, 0.0)              # auxStruct delta = zeta = 0

# NHB 2019 models: bounds and starts BY NAME; nhb_fit_kwargs puts them in each model's free-param order
BOUNDS_NHB = {
    'omega_sum': (0.0, 100.0),   # scale (theta's role); ub 100 = PT1 theta <= 100
    'beta_m':    (0.0, 1.0),     # weight of u(m) in the additive part (Eq 6)
    'beta_mult': (0.0, 1.0),     # 0 = additive, 1 = multiplicative
    'rho':       (0.1, 1.0),     # same as PT1 alpha (widening deferred)
    'gamma':     (0.1, 1.0),     # same as PT1 gamma
}
# wide: rho, gamma allowed > 1 (convex utility, S-shaped weighting). Additive fits pile up at 1 with BOUNDS_NHB.
BOUNDS_NHB_WIDE = BOUNDS_NHB | {'rho': (0.1, 3.0), 'gamma': (0.1, 3.0)}
# multiplicative: omega_sum lb 0.1 so multiplicative SU has exactly BOUNDS_PT1_HIGH_THETA
BOUNDS_NHB_OVERRIDES = {'multiplicative': {'omega_sum': (0.1, 100.0)}}
START_NHB = {'omega_sum': 10.0, 'beta_m': 0.5, 'beta_mult': 0.5, 'rho': 1.0, 'gamma': 1.0}   # omega/rho/gamma = authors' PT1 start


def nhb_fit_kwargs(structure, flavour, bounds=BOUNDS_NHB):
    """Everything fit_session needs for one NHB model: fit_session(df, **nhb_fit_kwargs('additive', 'SU')).

    bounds : dict {name: (lo, hi)}, e.g. BOUNDS_NHB (rho, gamma <= 1, as PT1) or BOUNDS_NHB_WIDE.
        BOUNDS_NHB_OVERRIDES (multiplicative omega_sum lb 0.1) is applied on top.

    Returns dict with nll, names, bounds, start; bounds and start are in the model's free-param order.
    """
    nll, names = NHB_MODELS[(structure, flavour)]
    bounds_by_name = bounds | BOUNDS_NHB_OVERRIDES.get(structure, {})
    return {
        'nll': nll,
        'names': names,
        'bounds': [bounds_by_name[n] for n in names],
        'start': tuple(START_NHB[n] for n in names),
    }

def fit_session(df, n_random=10, seed=0, bounds=BOUNDS_PT1, nll=nll_pt1,
                start=START_AUTHORS, names=('alpha', 'gamma', 'theta')):
    """Fit a PT model to one session by minimizing its NLL (L-BFGS-B, multistart).

    Runs one fit from `start` plus `n_random` fits from uniform random starts within
    `bounds`, and keeps the lowest NLL. Defaults = model 1 with the authors' bounds and start.

    Parameters
    ----------
    df : pd.DataFrame
        One session's trials; needs columns mag_L, prob_L, mag_R, prob_R, choice_L.
    n_random : int
        Number of random starts in addition to `start`.
    seed : int
        Seed for the random starts (reproducible fits).
    bounds : list of (low, high)
        One pair per parameter, same order as `names`.
    nll : callable
        nll(params, mag_L, prob_L, mag_R, prob_R, choice_L) -> float, e.g. nll_pt1, nll_pt2.
    start : sequence of float
        Fixed start (the authors' single start). Values outside `bounds` are clipped by L-BFGS-B.
    names : sequence of str
        Parameter names, in the order `nll` expects them.

    Returns
    -------
    dict
        One entry per name in `names` (best-fit value), plus:
        nll : best NLL over all starts.
        n_trials : number of trials in the session.
        converged : optimizer success flag for the best fit.
        best_start : index of the winning start (0 = `start`; ties at ~1e-10 make this
            uninformative, compare nll_authors_start - nll instead).
        nll_authors_start : NLL reached from `start` alone.
    """
    assert len(names) == len(bounds) == len(start), 'names, bounds, start must match the model'
    
    args = session_arrays(df)
    rng = np.random.default_rng(seed)
    lo, hi = np.array(bounds).T
    starts = [np.array(start)] + [rng.uniform(lo, hi) for _ in range(n_random)]

    fits = [minimize(nll, x0, args=args, method='L-BFGS-B', bounds=bounds) for x0 in starts]
    nlls = [f.fun for f in fits]
    best = int(np.argmin(nlls))

    return {
        **dict(zip(names, fits[best].x)),
        'nll': nlls[best], 'n_trials': len(df), 'converged': fits[best].success,
        'best_start': best, # if ==0, author start was best
        'nll_authors_start': nlls[0], # what the single start gives
                }

def fit_nhb_all(trials, bounds=BOUNDS_NHB, n_random=10, seed=0):
    """Fit all 12 NHB models to every session (in-sample). One row per (monkey, session, model).

    Columns: monkey, session, structure, flavour, k (free params), the fitted params (NaN where fixed),
    fit_session's outputs (nll, n_trials, converged, ...), bic = 2 nll + k ln n, and the settings
    (n_random, seed, rho_ub, gamma_ub) so a saved CSV records how it was made.
    """
    import pandas as pd
    rows = []
    for (monkey, session), df in trials.groupby(['monkey', 'session']):
        for structure, flavour in NHB_MODELS:
            kw = nhb_fit_kwargs(structure, flavour, bounds)
            r = fit_session(df, n_random=n_random, seed=seed, **kw)
            rows.append({'monkey': monkey, 'session': session, 'structure': structure,
                         'flavour': flavour, 'k': len(kw['names']), **r})
    fits = pd.DataFrame(rows)
    fits['bic'] = 2 * fits.nll + fits.k * np.log(fits.n_trials)
    fits['n_random'], fits['seed'] = n_random, seed
    fits['rho_ub'], fits['gamma_ub'] = bounds['rho'][1], bounds['gamma'][1]
    return fits


def make_folds(df, k=5, seed=0):
    """Assign each trial of ONE session to one of k CV folds, stratified by diagnostic trials.

    Diagnostic and non-diagnostic trials are shuffled separately, laid end to end (diagnostic first)
    and dealt round-robin into folds 0..k-1. So every fold gets ~n_diag/k diagnostic trials, and
    fold sizes differ by at most 1. The folds depend only on (df, k, seed), never on the model, so
    all models are scored on the same held-out trials (paired comparison).

    Returns
    -------
    np.ndarray of int, shape (len(df),): fold id per trial, in df's row order.
    """
    rng = np.random.default_rng(seed)
    diag = diagnostic_trials(df).to_numpy()
    order = np.r_[rng.permutation(np.flatnonzero(diag)), rng.permutation(np.flatnonzero(~diag))]
    folds = np.empty(len(df), dtype=int)
    folds[order] = np.arange(len(df)) % k
    return folds


def cv_nhb_all(trials, bounds=BOUNDS_NHB, k=5, fold_seed=0, n_random=10, seed=0, models=None):
    """k-fold cross-validated NLL of the NHB models, per session. One row per (session, model, fold).

    For each session: folds from make_folds (same for every model). For each model and fold j:
    fit on the other k-1 folds (fit_session, same multistart as the in-sample fits), then score
    the NLL of fold j's trials at the fitted parameters.
    CV-NLL of a (session, model) = sum of test_nll over its k folds (each trial held out once).

    Parameters
    ----------
    trials : DataFrame from load_trials() (unrounded, as for the in-sample fits).
    bounds : BOUNDS_NHB or BOUNDS_NHB_WIDE.
    k, fold_seed : number of folds and the seed of the fold split.
    n_random, seed : multistart settings passed to fit_session.
    models : list of (structure, flavour), default all 12 in NHB_MODELS.

    Returns
    -------
    DataFrame with monkey, session, structure, flavour, fold, the fitted params (NaN where fixed),
    train_nll, test_nll, n_train, n_test, n_test_diag, converged, and the settings
    (k, fold_seed, n_random, seed, rho_ub, gamma_ub).
    """
    import pandas as pd
    models = list(NHB_MODELS) if models is None else models
    rows = []
    for (monkey, session), df in trials.groupby(['monkey', 'session']):
        folds = make_folds(df, k=k, seed=fold_seed)
        diag = diagnostic_trials(df).to_numpy()
        for structure, flavour in models:
            kw = nhb_fit_kwargs(structure, flavour, bounds)
            for j in range(k):
                test = folds == j
                r = fit_session(df[~test], n_random=n_random, seed=seed, **kw)
                params = [r[n] for n in kw['names']]
                rows.append({
                    'monkey': monkey, 'session': session, 'structure': structure, 'flavour': flavour,
                    'fold': j, **{n: r[n] for n in kw['names']},
                    'train_nll': r['nll'], 'test_nll': kw['nll'](params, *session_arrays(df[test])),
                    'n_train': int((~test).sum()), 'n_test': int(test.sum()),
                    'n_test_diag': int(diag[test].sum()), 'converged': r['converged'],
                })
    cv = pd.DataFrame(rows)
    cv['k'], cv['fold_seed'], cv['n_random'], cv['seed'] = k, fold_seed, n_random, seed
    cv['rho_ub'], cv['gamma_ub'] = bounds['rho'][1], bounds['gamma'][1]
    return cv


def hybrid_beta_scaled(fits, trials, flavours=('EV', 'SU')):
    """Scaled beta_mult (models.beta_mult_scaled, both 'sd' and 'meanabs') for saved in-sample hybrid fits.

    fits : DataFrame from fit_nhb_all (one bound set; may carry a 'bounds' column). Fixed parameters
        are NaN there; rho, gamma are filled with 1 (EV-type flavours). Scales use each session's own trials.

    Returns DataFrame: monkey, session, flavour, [bounds], beta_mult_raw, beta_mult_sd, beta_mult_meanabs,
    sA_sd, sP_sd, sA_meanabs, sP_meanabs.
    """
    import pandas as pd
    h = fits[(fits.structure == 'hybrid') & fits.flavour.isin(flavours)].copy()
    h[['rho', 'gamma']] = h[['rho', 'gamma']].fillna(1.0)
    by_sess = dict(tuple(trials.groupby(['monkey', 'session'])))
    rows = []
    for r in h.itertuples():
        offers = session_arrays(by_sess[(r.monkey, r.session)])[:4]
        params = [getattr(r, n) for n in HYBRID_PARAMS]
        b_sd, sA_sd, sP_sd = beta_mult_scaled(params, *offers, scale='sd', return_scales=True)
        b_ma, sA_ma, sP_ma = beta_mult_scaled(params, *offers, scale='meanabs', return_scales=True)
        rows.append({'monkey': r.monkey, 'session': r.session, 'flavour': r.flavour,
                     **({'bounds': r.bounds} if 'bounds' in h else {}),
                     'beta_mult_raw': r.beta_mult, 'beta_mult_sd': b_sd, 'beta_mult_meanabs': b_ma,
                     'sA_sd': sA_sd, 'sP_sd': sP_sd, 'sA_meanabs': sA_ma, 'sP_meanabs': sP_ma})
    return pd.DataFrame(rows)
