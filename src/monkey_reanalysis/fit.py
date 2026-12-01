import numpy as np
from scipy.optimize import minimize

from monkey_reanalysis.models import NHB_MODELS, nll_pt1, session_arrays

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
