import pandas as pd
import pytest

from monkey_reanalysis.data import REPO, load_trials

pytestmark = pytest.mark.skipif(not (REPO / 'config.local.toml').exists(), reason='no local data')

def test_sources_agree():
    a, b = load_trials('cells'), load_trials('lfp')
    pd.testing.assert_frame_equal(a, b)

