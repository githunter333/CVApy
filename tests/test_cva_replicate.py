"""Training on several records and free-run comparison (cva_replicate)."""
import numpy as np
import pytest

from cva_replicate import (compare, error_growth, fit_levels,
                           free_run_record, join_records)


def _arx(u, a=(1.6, -0.8), b=(0.5, 0.3)):
    """A second-order linear system y(t) = a1 y(t-1) + a2 y(t-2) + b0 u(t)
    + b1 u(t-1): the linear model of fit_levels can represent it exactly."""
    y = np.zeros(len(u))
    for t in range(2, len(u)):
        y[t] = a[0] * y[t - 1] + a[1] * y[t - 2] + b[0] * u[t] + b[1] * u[t - 1]
    return y[:, None]


def test_join_records_zero_weight_at_each_start():
    r = [(np.ones(10), np.ones(10)), (np.ones(7), np.ones((7, 1)))]
    u, y, w = join_records(r, guard=3)
    assert u.shape == (17, 1) and y.shape == (17, 1)
    assert np.all(w[:3] == 0) and np.all(w[10:13] == 0)
    assert np.all(w[3:10] == 1) and np.all(w[13:] == 1)


def test_linear_model_from_three_levels_replicates_new_input():
    rng = np.random.default_rng(0)
    recs = []
    for L in (1.0, 3.0, 10.0):
        u = L * rng.standard_normal(3000)
        recs.append((u, _arx(u)))
    m = fit_levels(recs, fs=100.0, lags=4, hidden=0)
    u = 5.0 * rng.standard_normal(2000)
    y = _arx(u)
    p = free_run_record(m, u, y)
    c = compare(y, p, 100.0, skip=m.reach)
    assert c.nrmse[0] < 1e-6
    assert abs(c.rms_ratio[0] - 1) < 1e-6 and c.psd_db[0] < 1e-4


def test_compare_unrelated_signals():
    rng = np.random.default_rng(1)
    a, p = rng.standard_normal((2, 20000))
    c = compare(a, p, 1.0)
    assert abs(c.nrmse[0] - np.sqrt(2)) < 0.05
    assert abs(c.corr[0]) < 0.05
    assert c.psd_db[0] < 2.0     # same spectrum, up to the Welch scatter
    t, e = error_growth(a, p, 1.0)
    assert len(t) == 50 and np.all(np.abs(e - np.sqrt(2)) < 0.3)


def test_network_fit_on_levels_runs():
    pytest.importorskip('sklearn.cluster')
    pytest.importorskip('torch')
    rng = np.random.default_rng(2)
    recs = []
    for L in (0.5, 1.0):
        u = L * rng.standard_normal(1500)
        y = _arx(u)
        recs.append((u, y + 0.2 * y ** 3 / (1 + y ** 2)))
    m = fit_levels(recs, fs=100.0, lags=4, hidden=16, epochs=3, steps=3,
                   tune_epochs=2)
    u, y = recs[0]
    p = free_run_record(m, u, y)
    assert p.shape == y.shape and np.all(np.isfinite(p))
