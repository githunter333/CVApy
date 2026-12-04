"""Analyse Nonlinearity on a record too short for the mode tracks."""
import numpy as np

from cva_report import analyze_all


def test_a_short_record_skips_the_mode_tracks_in_one_line_each():
    rng = np.random.default_rng(0)
    fs, n = 2000.0, 1800                       # 0.9 s
    u = rng.standard_normal((n, 1))
    y = np.column_stack([np.convolve(u[:, 0], np.exp(-np.arange(50) / 9.0)
                                     * np.sin(np.arange(50) * 0.6))[:n],
                         rng.standard_normal(n)])
    res, log = analyze_all(u, y, fs)
    assert 'track' not in res and 'regimes' not in res
    assert 'mode tracks skipped: the analysis window is 0.90 s' in log
    assert 'regimes skipped' in log and 'level skipped' in log
    assert 'Traceback' not in log and 'KeyError' not in log
    assert 'spectra' in res and 'hos' in res   # the rest still runs


def test_a_record_shorter_than_one_coupling_segment_is_skipped():
    rng = np.random.default_rng(1)
    u, y = rng.standard_normal((600, 1)), rng.standard_normal((600, 2))
    res, log = analyze_all(u, y, 1000.0, steps=('spectra', 'coupling'))
    assert 'coupling skipped: the analysis window has 600 samples' in log
    assert 'Traceback' not in log
