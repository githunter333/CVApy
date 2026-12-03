"""MATLAB records: a .mat file holding one matrix reads like a text record."""
import numpy as np
from scipy.io import savemat

from cva_record import default_spec, load_signals, sniff_record


def test_mat_record_reads_like_text(tmp_path):
    rng = np.random.default_rng(0)
    a = rng.standard_normal((500, 4))
    p = tmp_path / 'rec.mat'
    savemat(p, {'Data': np.column_stack([a, np.full(500, np.nan)]),
                'note': 'x', 'small': np.ones((2, 2))})   # an empty channel
    info = sniff_record(p)
    assert (info.n_col, info.n_samp, info.time_col) == (4, 500, None)
    t, u, y, _ = load_signals(default_spec(info, fs=100.0), verbose=False)
    assert np.allclose(u[:, 0], a[:, 0]) and np.allclose(y, a[:, 1:])
    assert np.isclose(t[1] - t[0], 0.01)

    # a time column is recognised, and a matrix stored channels by samples
    # is turned
    b = np.column_stack([np.arange(500) / 250.0, a[:, :2]])
    savemat(p, {'Data': b.T})
    info = sniff_record(p)
    assert info.time_col == 0 and np.isclose(info.fs, 250.0)
    assert info.n_samp == 500
