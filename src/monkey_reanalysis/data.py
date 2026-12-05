# load and deduplicate behavioral trials from Veselic et al. 2025 dataset
import tomllib
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import scipy.io as sio

REPO = Path(__file__).resolve().parents[2]
FIELDS = ["Left_pay", "Left_prob", "Right_pay", "Right_prob", "ChML", "ChMR", "Rewarded", "Prob_top"]
MONKEY = {0: 'F', 1: 'M'} # verified against sessionF/M

# expected dataset size (checked 2026-11-27 against both AuxiliaryCells and auxLFP)
N_SESSIONS = {'F': 25, 'M': 29}
N_TRIALS = 12540


def data_dir() -> Path:
    cfg = tomllib.loads((REPO / 'config.local.toml').read_text())
    return (REPO / cfg['data_dir']).resolve()


def _load_records(source: str, d: Path) -> tuple[list[dict], np.ndarray]:
    """Return the per-unit (or per-channel) behavior records and their (n_records, 14) lookup table."""
    if source == 'cells':
        recs = sio.loadmat(d / 'AuxiliaryCells.mat', simplify_cells=True)['AuxiliaryCells']
        key = 'unitSessions'
    elif source == 'lfp':
        recs = sio.loadmat(d / 'auxLFP.mat', simplify_cells=True)['auxLFP']
        recs = [e['ch'] for e in recs]  # auxLFP wraps the fields in a .ch sub-struct
        key = 'chanSessions'
    else:
        raise ValueError(f"source must be 'cells' or 'lfp', got {source!r}")

    with h5py.File(d / 'auxStruct.mat', 'r') as h:
        ds = h[f'auxStruct/{key}']
        assert isinstance(ds, h5py.Dataset), f'auxStruct/{key} is not a dataset'
        lookup = ds[()].T  # v7.3 stores transposed: (14, n) -> (n, 14)

    assert len(recs) == len(lookup), f'{len(recs)} records but {len(lookup)} lookup rows'
    return recs, lookup


def _rt_from_codes(codes) -> np.ndarray:
    """Per-trial RT (ms) = time of event code 4 minus time of event code 62, as in the authors'
    util/load_cfg_values.m (`trialRT(j) = foo(foo(:,1)==4,2) - foo(foo(:,1)==62,2)`). Each trial's Codes is an
    (n_events, 2) array of (code, time ms). Code meanings are not documented in the code; 62 -> 4 is the
    authors' RT definition (plausibly cue onset -> response). Values are capped at 2000 ms in the data.
    """
    rt = []
    for cc in codes:
        cc = np.asarray(cc)
        t62, t4 = cc[cc[:, 0] == 62, 1], cc[cc[:, 0] == 4, 1]
        assert len(t62) == 1 and len(t4) == 1, 'expected exactly one code 62 and one code 4 per trial'
        rt.append(float(t4[0]) - float(t62[0]))
    return np.array(rt)


def load_trials(source: str = 'cells') -> pd.DataFrame:
    """
    One row per unique trial. Deduplicate per-unit/per-channel copies by (monkey, session)

    Parameters
    ----------
    source : {'cells', 'lfp'}
        'cells' = AuxiliaryCells.mat + unitSessions (724 units, used for the model fits)
        'lfp'   = auxLFP.mat + chanSessions (497 channels, used for Fig 1B-C)
        Both give identical trials.

    Returns
    -------
    pd.DataFrame with columns
        monkey   : 'F' or 'M'
        session  : session number (only unique WITHIN a monkey; key is (monkey, session))
        trial    : 0-based position within the session in file order (time order unverified)
        mag_L, prob_L, mag_R, prob_R : cue values of the left/right option
        choice_L : 1 if the left option was chosen, else 0
        rewarded : raw `Rewarded` field
        rt       : reaction time in ms (event code 4 minus code 62; see _rt_from_codes)
        prob_top : True if the probability cue was on top (raw `Prob_top` == 1; 2 = magnitude on top).
                   Coding confirmed by project Claude 2026-12-04 (authors' generateAngleRegressor.m, spatial_values).
    """
    recs, lookup = _load_records(source, data_dir())

    # 1. dedupe by LABEL (monkey, session), never by position in the list
    kept: dict[tuple[int, int], dict] = {}
    for rec, row in zip(recs, lookup):
        k = (int(row[5]), int(row[1]))  # MATLAB cols 6 (monkey) and 2 (session)
        if k not in kept:
            kept[k] = rec
        else:
            # every copy of a session must carry identical behavior
            for f in FIELDS:
                assert np.array_equal(kept[k][f], rec[f]), f'{k}: field {f} differs between copies'
            assert np.array_equal(_rt_from_codes(kept[k]['Codes']), _rt_from_codes(rec['Codes'])), f'{k}: RT differs'

    # 2. one DataFrame per session, then stack
    frames = []
    for (monkey, session), rec in sorted(kept.items()):
        chml, chmr = rec['ChML'], rec['ChMR']
        # exactly one side has a nonzero chosen magnitude on every trial
        assert np.all((chml > 0) ^ (chmr > 0)), f'ambiguous choice in {(monkey, session)}'
        assert np.isin(rec['Prob_top'], [1, 2]).all(), f'unexpected Prob_top code in {(monkey, session)}'

        frames.append(pd.DataFrame({
            'monkey': MONKEY[monkey],
            'session': session,
            'trial': np.arange(len(chml)),
            'mag_L': rec['Left_pay'],
            'prob_L': rec['Left_prob'],
            'mag_R': rec['Right_pay'],
            'prob_R': rec['Right_prob'],
            'choice_L': (chml > 0).astype(int),
            'rewarded': rec['Rewarded'],
            'prob_top': rec['Prob_top'] == 1,
            'rt': _rt_from_codes(rec['Codes']),
        }))
    trials = pd.concat(frames, ignore_index=True)

    # 3. sanity checks against known dataset size
    n_sess = trials.groupby('monkey').session.nunique().to_dict()
    assert n_sess == N_SESSIONS, f'sessions per monkey {n_sess}, expected {N_SESSIONS}'
    assert len(trials) == N_TRIALS, f'{len(trials)} trials, expected {N_TRIALS}'

    return trials


def diagnostic_trials(df: pd.DataFrame) -> pd.Series:
    """True where EV (m*p) and equal-weight additive (m+p) prefer opposite options.

    Both rules in their simplest form (no rho, gamma, omega), so this is a rough design property of
    the trial, not a model-based quantity. Ties under either rule count as not diagnostic.
    Cue values are rounded to 2 dp first: raw levels carry float noise (0.5499999...) that
    would turn exact ties into tiny nonzero differences.
    """
    mL, pL, mR, pR = (df[c].round(2) for c in ('mag_L', 'prob_L', 'mag_R', 'prob_R'))
    d_ev = (mL * pL - mR * pR).round(6)
    d_add = ((mL + pL) - (mR + pR)).round(6)
    return np.sign(d_ev) * np.sign(d_add) < 0
