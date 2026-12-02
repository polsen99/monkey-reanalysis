import pandas as pd
import pytest

from monkey_reanalysis.data import REPO, load_trials

pytestmark = pytest.mark.skipif(not (REPO / 'config.local.toml').exists(), reason='no local data')

def test_sources_agree():
    a, b = load_trials('cells'), load_trials('lfp')
    pd.testing.assert_frame_equal(a, b)



def test_fig1b_published_indexing_matches_paper():
    """Authors' indexing loop reproduces the published Fig 1B summary (mean 76.7%, max 84.1%); F unaffected."""
    from monkey_reanalysis.replication import fig1b_session_accuracy
    acc = fig1b_session_accuracy()
    assert len(acc) == 54
    assert round(acc.acc_published.mean() * 100, 1) == 76.7
    assert round(acc.acc_published.max() * 100, 1) == 84.1


def test_pt1_fits_match_authors():
    """Our PT1 (theta <= 10) alpha, gamma match the authors' inverted values on all 54 sessions."""
    from monkey_reanalysis.data import REPO
    from monkey_reanalysis.replication import load_author_fits
    pt1 = pd.read_csv(REPO / 'results' / 'pt1_fits.csv').merge(load_author_fits(), on=['monkey', 'session'], validate='one_to_one')
    assert len(pt1) == 54
    assert (pt1.alpha - pt1.alpha_auth).abs().max() < 1e-4
    assert (pt1.gamma - pt1.gamma_auth).abs().max() < 1e-4
