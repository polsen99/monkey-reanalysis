"""PT value functions (Veselic et al. 2025, Cell).

Paper notation -> code:
    - w_M -> u(M, alpha)
    - w_P -> w(P, gamma)
    - paper's beta = gamma here.
"""
import numpy as np
from scipy.special import expit, log_expit  # pyright: ignore[reportAttributeAccessIssue]  (compiled ufunc; exists at runtime, missing from scipy's type stubs)

PT_COLS = ('mag_L', 'prob_L', 'mag_R', 'prob_R', 'choice_L')   # order of nll_pt1's data args
HYBRID_PARAMS = ('omega_sum', 'beta_m', 'beta_mult', 'rho', 'gamma')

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

def nll_pt3_asis(params, mag_L, prob_L, mag_R, prob_R, choice_L):
    """Negative log-likelihood of PT model 3 as the authors' code computes it (fit_ProspectTheory3.m).

    For replication only: reproduces two bugs in the authors' code (see Notes).

    rep_t = 1 if choice_t == choice_{t-1} (t >= 2), else 0        <- uses the CURRENT choice
    P(chosen_t) = (1 - delta) * sigmoid(theta * (s_t * (SV_L - SV_R) + zeta * rep_t))
    s_t = +1 if chose left, -1 if right;  SV = M**alpha * exp(-(-ln P)**gamma)
    NLL = -sum_t log P(chosen_t)

    Parameters
    ----------
    params : sequence of 5 floats, ORDER = (alpha, gamma, theta, delta, zeta)
        alpha : utility curvature. Authors' bounds [0.1, 1].
        gamma : Prelec curvature (paper's beta). Bounds [0.1, 1].
        theta : inverse temperature. Bounds [0.1, 10].
        delta : "lapse" rate. Bounds [0.1, 1]. Here it only scales the likelihood down (see Notes);
            delta = 1 gives log(0) = -inf.
        zeta : side-repetition bonus, in SV units (inside theta). Bounds [-0.1, 0.1].
        Authors' start (auxStruct): (1, 1, 10, 0, 0).
    mag_L, prob_L, mag_R, prob_R : np.ndarray, shape (n_trials,)
        Cue values of the left/right option on each trial.
    choice_L : np.ndarray of {0, 1}, shape (n_trials,)
        1 if the left option was chosen. Must be one session in chronological order.

    Returns
    -------
    float
        Summed NLL over trials (lower = better fit).

    Notes
    -----
    - The authors' perseveranceL/R vectors (repeat AND chose L / repeat AND chose R) combine into
      `rep` when we only evaluate the chosen option. The zeta term always favors the chosen option,
      so it is not multiplied by s.
    - Bug 1 (leak): rep uses the current choice, so zeta > 0 always helps. The paper's model uses
      only the previous choice (ch_S = +-1); see nll_pt3.
    - Bug 2 (lapse): the authors' lapse term delta * (1/(1+exp(pers*zeta)))' uses mrdivide (`/`) on a
      column vector, not element-wise `./`. That solves x*v = 1 and gives ~0 on all but one trial,
      so it is dropped here: P(L) + P(R) = 1 - delta, not 1. Matches MATLAB except on one trial per session.
    """
    alpha, gamma, theta, delta, zeta = params
    s = 2 * choice_L - 1
    rep = np.r_[0, (choice_L[1:] == choice_L[:-1]).astype(float)]
    dsv = sv(mag_L, prob_L, alpha, gamma) - sv(mag_R, prob_R, alpha, gamma)
    log_p = np.log(1 - delta) + log_expit(theta * (s * dsv + zeta * rep))
    return -np.sum(log_p)

def nll_pt3(params, mag_L, prob_L, mag_R, prob_R, choice_L, lapse_sign=-1):
    """Negative log-likelihood of PT model 3 as the paper defines it, with the code's bugs fixed.

    PT + lapse + side-repetition bias (Veselic et al. 2025 Methods; Bongioanni et al.):
    ch_t = +1 if chose left on trial t-1, -1 if right, 0 on the first trial (no history)
    P(left_t) = (1 - delta) * sigmoid(theta * (SV_L - SV_R + zeta * ch_t))      # engaged
              + delta * sigmoid(lapse_sign * zeta * ch_t)                       # lapse: side habit only
    NLL = -sum_t log P(chosen_t)
    zeta = 0 -> model 2 (lapse = delta / 2);  zeta = delta = 0 -> model 1.

    Parameters
    ----------
    params : sequence of 5 floats, ORDER = (alpha, gamma, theta, delta, zeta)
        alpha : utility curvature, [0.1, 1].
        gamma : Prelec curvature (paper's beta), [0.1, 1].
        theta : inverse temperature. Authors' ub 10; the cap biases alpha, gamma (try 100).
        delta : lapse rate in [0, 1] (authors' lb 0.1 removed so model 2 is nested).
        zeta : side-repetition bias, in SV units inside theta; > 0 = tends to repeat the last side.
            Authors' bounds [-0.1, 0.1] make it nearly inert; [-1, 1] is a reasonable widening.
    mag_L, prob_L, mag_R, prob_R : np.ndarray, shape (n_trials,)
        Cue values of the left/right option on each trial.
    choice_L : np.ndarray of {0, 1}, shape (n_trials,)
        1 if the left option was chosen. Must be one session in chronological order.
    lapse_sign : {-1, +1}
        -1 = paper as printed (lapse term delta / (1 + e^{ch * zeta})): for zeta > 0, engaged
        choices favor repeating but lapses favor switching (likely a sign error).
        +1 = consistent: lapses also favor repeating. Pass via functools.partial to fit_session.

    Returns
    -------
    float
        Summed NLL over trials (lower = better fit).

    Notes
    -----
    Fixes vs the authors' code: ch uses only the previous choice (no current-choice leak), coded
    +-1 as in the paper; the lapse term is element-wise. Multiplying by s turns P(left) into
    P(chosen) for both terms, as sigmoid(-x) = 1 - sigmoid(x).
    """
    alpha, gamma, theta, delta, zeta = params
    s = 2 * choice_L - 1            # chosen side, +-1
    c_prev = np.r_[0, s[:-1]]       # previous side 
    dsv = sv(mag_L, prob_L, alpha, gamma) - sv(mag_R, prob_R, alpha, gamma)
    p_engaged = expit(s * theta * (dsv + zeta * c_prev)) # P(chosen|engaged)
    p_lapse = expit(lapse_sign*s * zeta * c_prev)                  # P(chosen|lapse)
    p_chosen = (1 - delta) * p_engaged + delta * p_lapse
    return -np.sum(np.log(p_chosen))

def nll_hybrid(params, mag_L, prob_L, mag_R, prob_R, choice_L, ):
    """
    NLL of NHB2019 hybrid model (Farashahi et al. 2019, Eq 7) in beta form

    u(m) = m**rho (eq9), w(p) = exp(-(-ln p)**gamma) (eq10)
    SV = omega_sum * [ (1 - beta_mult) * (beta_m * u(m) + (1 - beta_m) * w(p))
                       + beta_mult * u(m) * w(p) ]
    P(left) = sigmoid(SV_L - SV_R)   (Eq 8, no beta_0 / stay term)

    Parameters
    ----------
    params : sequence of 5 floats, ORDER = HYBRID_PARAMS = (omega_sum, beta_m, beta_mult, rho, gamma)
        omega_sum : overall scale (= omega_m + omega_p + omega_mult); plays the role of PT1's theta.
        beta_m    : weight of u(m) within the additive part; beta_p = 1 - beta_m (Eq 6). [0, 1]
        beta_mult : 0 = purely additive, 1 = purely multiplicative. [0, 1]
        rho       : utility exponent. rho = 1 -> u(m) = m.
        gamma     : Prelec curvature. gamma = 1 -> w(p) = p.
    mag_L, prob_L, mag_R, prob_R, choice_L : as in nll_pt1.

    Returns
    -------
    float
        Summed NLL over trials

    Notes
    -----
    Always takes all 5 params. Reduced flavor models (additive, multiplicative, EV/EU/SV/SU)
    fix some params via wrapper functions, so none of the wrappers have free params that don't affect NLL
    """
    omega_sum, beta_m, beta_mult, rho, gamma = params 

    def value(m, p):
        um, wp = u(m, rho), w(p, gamma)
        return omega_sum * ((1 - beta_mult) * (beta_m * um + (1 - beta_m) * wp) + beta_mult * um * wp) ## omega_sum does job of theta in PT equations
    z = value(mag_L, prob_L) - value(mag_R, prob_R)
    return -np.sum(choice_L * z - np.logaddexp(0, z))

def make_nll(fixed):
    """Build a reduced NHB model from nll_hybrid by fixing some of its parameters.

    Parameters
    ----------
    fixed : dict {name: value}, names from HYBRID_PARAMS
        Parameters held constant. E.g. {'beta_mult': 1, 'beta_m': 0.5} -> multiplicative.

    Returns
    -------
    nll : callable(params, mag_L, prob_L, mag_R, prob_R, choice_L) -> float
        Same signature as nll_pt1, so fit_session works unchanged. `params` holds only the
        free parameters, in HYBRID_PARAMS order.
    free_names : tuple of str
        Names of the free parameters, in the order nll expects (pass to fit_session(names=...)).
    """
    unknown = set(fixed) - set(HYBRID_PARAMS)
    if unknown:
        raise ValueError(f'unknown parameter(s) {unknown}; expected names from {HYBRID_PARAMS}')
    free_names = tuple(n for n in HYBRID_PARAMS if n not in fixed)

    def nll(params, mag_L, prob_L, mag_R, prob_R, choice_L):
        if len(params) != len(free_names):
            raise ValueError(f'expected {len(free_names)} params {free_names}, got {len(params)}')
        free = iter(params)
        full = [fixed[n] if n in fixed else next(free) for n in HYBRID_PARAMS]
        return nll_hybrid(full, mag_L, prob_L, mag_R, prob_R, choice_L)

    return nll, free_names


# the 12 NHB 2019 models = structure x flavour, each a dict of fixed parameters
STRUCTURES = {
    'additive':       {'beta_mult': 0},
    'multiplicative': {'beta_mult': 1, 'beta_m': 0.5},   # beta_m has no effect when beta_mult = 1
    'hybrid':         {},
}
FLAVOURS = {
    'EV':    {'rho': 1, 'gamma': 1},   # u(m) = m, w(p) = p
    'EV+PW': {'rho': 1},               # Prelec w(p) only
    'EU':    {'gamma': 1},             # power u(m) only
    'SU':    {},                       # both
}
NHB_MODELS = {(s, f): make_nll(STRUCTURES[s] | FLAVOURS[f]) for s in STRUCTURES for f in FLAVOURS}


def beta_mult_scaled(params, mag_L, prob_L, mag_R, prob_R, scale='sd', return_scales=False):
    """beta_mult rescaled so the additive and multiplicative terms are on the same footing (post hoc, no refit).

    In nll_hybrid, SV_L - SV_R = omega_sum * [(1 - beta_mult) * dA + beta_mult * dP], with per trial
        A = beta_m * u(m) + (1 - beta_m) * w(p)  (additive part),  P = u(m) * w(p)  (product),
        dA = A_L - A_R, dP = P_L - P_R.
    A term's push on choice ~ its weight x the typical size of its trial differences (s_A, s_P), so
        beta_scaled = beta_mult * s_P / ((1 - beta_mult) * s_A + beta_mult * s_P)
    = the product term's share of the choice push. With rho, gamma, beta_m fixed, rescaling dA and dP by
    constants is a reparameterization of the hybrid, so the fit (max likelihood, CV-NLL) is unchanged.
    omega_sum cancels in the ratio.

    Parameters
    ----------
    params : sequence in HYBRID_PARAMS order (omega_sum, beta_m, beta_mult, rho, gamma). For EV-type
        flavours pass rho = gamma = 1.
    mag_L, prob_L, mag_R, prob_R : arrays of the trials that define the scale (normally the session's trials).
    scale : 'sd' (population SD of dA, dP) or 'meanabs' (mean |dA|, mean |dP|, robust to a few large gaps).
    return_scales : also return (s_A, s_P).

    Returns
    -------
    float beta_scaled in [0, 1], or (beta_scaled, s_A, s_P). If the denominator is 0, returns beta_mult.
    """
    _, beta_m, beta_mult, rho, gamma = params

    def parts(m, p):
        um, wp = u(m, rho), w(p, gamma)
        return beta_m * um + (1 - beta_m) * wp, um * wp

    A_L, P_L = parts(mag_L, prob_L)
    A_R, P_R = parts(mag_R, prob_R)
    dA, dP = A_L - A_R, P_L - P_R
    if scale == 'sd':
        sA, sP = np.std(dA), np.std(dP)
    elif scale == 'meanabs':
        sA, sP = np.mean(np.abs(dA)), np.mean(np.abs(dP))
    else:
        raise ValueError(f"scale must be 'sd' or 'meanabs', got {scale!r}")

    denom = (1 - beta_mult) * sA + beta_mult * sP
    b = beta_mult if denom == 0 else beta_mult * sP / denom
    return (b, sA, sP) if return_scales else b
