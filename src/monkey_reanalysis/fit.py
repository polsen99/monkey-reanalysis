import numpy as np
from scipy.optimize import minimize

from monkey_reanalysis.models import nll_pt1, session_arrays

BOUNDS_PT1 = [(0.1, 1), (0.1, 1), (0.1, 10)]     # (alpha, gamma, theta), authors' fit_ProspectTheory1.m
START_AUTHORS = (1.0, 1.0, 10.0)                  # auxStruct.alpha/gamma/theta

def fit_session(df, n_random=10, seed=0, bounds=BOUNDS_PT1):
    """
    Fit prospect theory model 1 to one session: authors' start + n_random uniform starts
    
    Returns
    -------
    dict of params
        alpha, gamma, theta, nll, n_trials, converged, best_start, nll_authors_start
    """
    args = session_arrays(df)
    rng = np.random.default_rng(seed)
    lo, hi = np.array(bounds).T
    starts = [np.array(START_AUTHORS)] + [rng.uniform(lo, hi) for _ in range(n_random)]

    fits = [minimize(nll_pt1, x0, args=args, method='L-BFGS-B', bounds=bounds) for x0 in starts]
    nlls = [f.fun for f in fits]
    best = int(np.argmin(nlls))

    return {
        'alpha': fits[best].x[0], 'gamma': fits[best].x[1], 'theta': fits[best].x[2],
        'nll': nlls[best], 'n_trials': len(df), 'converged': fits[best].success,
        'best_start': best, # if ==0, author start was best
        'nll_authors_start': nlls[0], # what the single start gives
                }