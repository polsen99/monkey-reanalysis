"""Quantities from the authors' (Veselic et al. 2025) code and saved results, for replication checks.

Logic moved here from nb01 (Fig 1B) and nb02 (authors' alpha, gamma) so the summary notebook can import it.
"""
import h5py
import numpy as np
import pandas as pd

from monkey_reanalysis.data import MONKEY, _load_records, data_dir

MAG_LEVELS = np.array([0.15, 0.35, 0.55, 0.75, 0.95])
PROB_LEVELS = np.array([0.1, 0.3, 0.5, 0.7, 0.9])


def _dataset(h, key) -> np.ndarray:
    """Read an HDF5 dataset as an array (checks it is a Dataset, not a Group; also satisfies the type checker)."""
    ds = h[key]
    assert isinstance(ds, h5py.Dataset), f'{key} is not a dataset'
    return ds[()]


def _read_cells(h, name):
    """Read a 54x1 MATLAB cell array of 1x5 vectors -> (54, 5) array."""
    refs = h[f'data_file/{name}'][()].ravel()
    return np.array([h[r][()].ravel() for r in refs])


def load_author_fits() -> pd.DataFrame:
    """Authors' per-session PT1 alpha, gamma, recovered from subjective_value_results.mat.

    The file stores u(M) and w(P) at the 5 cue levels (sub_estimates_mag/prob), not the parameters
    (`beh_pred` is something else). Inverting u = M**alpha and w = exp(-(-ln P)**gamma) gives one
    alpha / gamma per level; they agree to float precision, so we take the mean. theta is not saved.

    Returns DataFrame: monkey, session, alpha_auth, gamma_auth (54 rows).
    """
    d = data_dir()
    with h5py.File(d / 'subjective_value_results.mat') as h:
        u_auth = _read_cells(h, 'sub_estimates_mag')
        w_auth = _read_cells(h, 'sub_estimates_prob')
    with h5py.File(d / 'auxStruct.mat') as h:
        sess_order = _dataset(h, 'auxStruct/sessions').ravel().astype(int)   # sessionsF (25) ++ sessionsM (29)

    alpha_lv = np.log(u_auth) / np.log(MAG_LEVELS)
    gamma_lv = np.log(-np.log(w_auth)) / np.log(-np.log(PROB_LEVELS))
    assert np.ptp(alpha_lv, axis=1).max() < 1e-6 and np.ptp(gamma_lv, axis=1).max() < 1e-6
    return pd.DataFrame({
        'monkey': ['F'] * 25 + ['M'] * 29,
        'session': sess_order,
        'alpha_auth': alpha_lv.mean(axis=1),
        'gamma_auth': gamma_lv.mean(axis=1),
    })


def fig1b_session_accuracy() -> pd.DataFrame:
    """Per-session choice accuracy (chose the higher-EV option) as in Fig 1B, two ways.

    acc_corrected : mean over the session's LFP channels (all copies are the same trials).
    acc_published : the authors' loop (figure1_BehaviourValue.m). Its mask is built from ONE monkey's
        channel list but indexes the full channel array, so both monkeys index from channel 1:
        monkey M's values are averages of monkey F channels. F's values are unaffected.

    Returns DataFrame: monkey, session, acc_corrected, acc_published (54 rows).
    """
    recs, chan = _load_records('lfp', data_dir())
    acc = []
    for c in recs:
        ev_l, ev_r = c['Left_pay'] * c['Left_prob'], c['Right_pay'] * c['Right_prob']
        acc.append(((c['ChML'] > 0) == (ev_l > ev_r)).mean())
    acc = np.array(acc)
    mon, ses = chan[:, 5].astype(int), chan[:, 1].astype(int)

    rows = []
    for an in (0, 1):
        cur = ses[mon == an]
        for s in np.unique(cur):
            buggy = np.zeros(len(acc), bool)
            buggy[:len(cur)] = cur == s                       # authors' indexing, replicated literally
            rows.append({'monkey': MONKEY[an], 'session': int(s),
                         'acc_corrected': acc[(mon == an) & (ses == s)].mean(),
                         'acc_published': acc[buggy].mean()})
    out = pd.DataFrame(rows)
    f = out.monkey == 'F'
    assert np.allclose(out.loc[f, 'acc_corrected'], out.loc[f, 'acc_published'])   # F unaffected
    return out


def session_info() -> pd.DataFrame:
    """Stimulus set and day-within-set per session, from auxStruct.dayInformation_stimSet (per unit; col 1 = day,
    col 2 = stimulus set). Day 1 = first day with a new stimulus set. Set number never decreases with session
    number and day counts up within a set, so session numbers are chronological.

    Returns DataFrame: monkey, session, stimset, day, order (1 = first session of that monkey).
    """
    with h5py.File(data_dir() / 'auxStruct.mat') as h:
        di = _dataset(h, 'auxStruct/dayInformation_stimSet').T          # (724 units, 2)
        us = _dataset(h, 'auxStruct/unitSessions').T                    # (724 units, 14)
    info = pd.DataFrame({'monkey': pd.Series(us[:, 5].astype(int)).map(MONKEY), 'session': us[:, 1].astype(int),
                         'day': di[:, 0].astype(int), 'stimset': di[:, 1].astype(int)})
    assert (info.groupby(['monkey', 'session'])[['day', 'stimset']].nunique() == 1).all().all()   # one value per session
    info = info.drop_duplicates(['monkey', 'session']).sort_values(['monkey', 'session']).reset_index(drop=True)
    assert (info.groupby('monkey').stimset.diff().dropna() >= 0).all()                          # chronological
    info['order'] = info.groupby('monkey').cumcount() + 1
    return info[['monkey', 'session', 'stimset', 'day', 'order']]
