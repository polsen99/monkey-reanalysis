"""PT value functions (Veselic et al. 2025, Cell).

Paper notation -> code:
    - w_M -> u(M, alpha)
    - w_P -> w(P, gamma)
    - paper's beta = gamma here.
"""
import numpy as np
from scipy.special import expit  # pyright: ignore[reportAttributeAccessIssue]  (compiled ufunc; exists at runtime, missing from scipy's type stubs)

PT_COLS = ('mag_L', 'prob_L', 'mag_R', 'prob_R', 'choice_L')   # order of nll_pt1's data args

def session_arrays(df):
    """Arrays for nll_pt1, in PT_COLS order."""
    return tuple(df[c].to_numpy() for c in PT_COLS)

def u(M, alpha):
    """Utility of magnitude: u(M) = M**alpha"""
    return M ** alpha

def w(P, gamma):
    """Prelec (1998) one-parameter probability weighting: w(P) = exp(-(-ln P)**gamma).

    Parameters
    ----------
    P : float or np.ndarray
        Objective reward probability, in (0, 1]. P = 0 is undefined (log 0); task uses 0.1-0.9.
    gamma : float
        Curvature. gamma = 1 -> w(P) = P (no distortion).
        gamma < 1 -> inverse-S: small P overweighted, large P underweighted.
        gamma > 1 -> S-shaped (the reverse).
        Fixed point at P = 1/e (~0.37) for every gamma. Authors' bounds: [0.1, 1].

    Returns
    -------
    float or np.ndarray
        Subjective decision weight, same shape as P.
    """
    return np.exp(-(-np.log(P)) ** gamma)

def sv(M, P, alpha, gamma):
    """Multiplicative subjective value"""
    return u(M, alpha)*w(P, gamma)

def nll_pt1(params, mag_L, prob_L, mag_R, prob_R, choice_L):
    """
    Negative log-likelihood of PT model 1 (Veselic et al. 2025; authors' fit_ProspectTheory1.m).

    SV = u(M, alpha) * w(P, gamma)
    P(left) = sigmoid(z),  z = theta * (SV_L - SV_R)
    NLL = -sum_t [ y_t * z_t - log(1 + exp(z_t)) ],  y_t = choice_L
    (the stable form of -sum log P(chosen); never evaluates log(0)).

    Parameters
    ----------
    params : sequence of 3 floats, ORDER = (alpha, gamma, theta)
        alpha : utility curvature. Authors' bounds [0.1, 1].
        gamma : Prelec curvature (paper's beta). Bounds [0.1, 1].
        theta : inverse temperature (choice consistency). Bounds [0.1, 10].
    mag_L, prob_L, mag_R, prob_R : np.ndarray, shape (n_trials,)
        Cue values of the left/right option on each trial.
    choice_L : np.ndarray of {0, 1}, shape (n_trials,)
        1 if the left option was chosen.

    Returns
    -------
    float
        Summed NLL over trials (lower = better fit). Not comparable across sessions with
        different trial counts without normalizing.

    Notes
    -----
    No side-bias or lapse term. With alpha = gamma = 1 this is a no-intercept logistic
    regression of choice_L on (EV_L - EV_R) with slope theta.
    """
    alpha, gamma, theta = params
    z = theta * (sv(mag_L, prob_L, alpha, gamma) - sv(mag_R, prob_R, alpha, gamma))
    return -np.sum((choice_L * z) - np.logaddexp(0, z))

def simulate_choices(params, mag_L, prob_L, mag_R, prob_R, rng):
    """Simulate choices from PT model 1 (forward model of nll_pt1).
    
    Returns choice_L as 0/1 ints."""
    alpha, gamma, theta = params
    z = theta * (sv(mag_L, prob_L, alpha, gamma) - sv(mag_R, prob_R, alpha, gamma))
    p_left = expit(z)
    return (rng.random(len(z)) < p_left).astype(int)

def nll_pt2(params, mag_L, prob_L, mag_R, prob_R, choice_L):
    """Negative log-likelihood of PT model 2: PT + lapse (authors' fit_ProspectTheory2.m).

    SV = u(M, alpha) * w(P, gamma) = M**alpha * exp(-(-ln P)**gamma)
    P(left) = (1 - delta) * sigmoid(z) + delta / 2,   z = theta * (SV_L - SV_R)
    NLL = -sum_t log P(chosen_t)
    With prob. delta the monkey ignores the offers and picks a side at random (lapse);
    otherwise it chooses by a logistic comparison of subjective values.

    Parameters
    ----------
    params : sequence of 4 floats, ORDER = (alpha, gamma, theta, delta)
        alpha : utility curvature. Authors' bounds [0.1, 1].
        gamma : Prelec curvature (paper's beta). Bounds [0.1, 1].
        theta : inverse temperature (choice consistency). Bounds [0.1, 10].
        delta : lapse rate in [0, 1]. delta = 0 -> plain PT (model 1); delta = 1 -> coin flip.
            Authors' bounds [0.1, 1] force >= 10% lapses (bug: model 1 is then not nested).
    mag_L, prob_L, mag_R, prob_R : np.ndarray, shape (n_trials,)
        Cue values of the left/right option on each trial.
    choice_L : np.ndarray of {0, 1}, shape (n_trials,)
        1 if the left option was chosen.

    Returns
    -------
    float
        Summed NLL over trials (lower = better fit). Not comparable across sessions with
        different trial counts without normalizing.

    Notes
    -----
    The log of a mixture has no logaddexp-style simplification, so log P is computed directly.
    P(chosen) uses sigmoid(s * z) with s = +1 (chose left) / -1 (chose right), NOT 1 - P(left):
    for z >~ 37, expit(z) rounds to 1.0 in float64, so 1 - P(left) = 0 and log gives -inf
    (hit with theta ub 100 and delta = 0). expit(s * z) only underflows for s * z < ~-745.
    """
    alpha, gamma, theta, delta = params
    z = theta * (sv(mag_L, prob_L, alpha, gamma) - sv(mag_R, prob_R, alpha, gamma))
    s = 2 * choice_L - 1                                   # +1 if chose left, -1 if right
    p_chosen = (1 - delta) * expit(s * z) + delta / 2      # sigma(-z) = 1 - sigma(z), no cancellation
    return -np.sum(np.log(p_chosen))
    