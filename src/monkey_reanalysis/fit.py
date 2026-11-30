import numpy as np
from scipy.optimize import minimize

from monkey_reanalysis.models import nll_pt1, session_arrays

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