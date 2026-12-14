"""Solving for the drive that produces a target response (cva_inverse)."""
import numpy as np
import pytest

from cva_inverse import (frf_drive, narx_frf, sequential_drive,
                         twr_iterate)
from cva_replicate import fit_levels


def _arx(u, a=(1.6, -0.8), b=(0.5, 0.3)):
    """y(t) = a1 y(t-1) + a2 y(t-2) + b0 u(t) + b1 u(t-1)."""
    u = np.asarray(u, float).ravel()
    y = np.zeros(len(u))
    for t in range(2, len(u)):
        y[t] = a[0] * y[t - 1] + a[1] * y[t - 2] + b[0] * u[t] + b[1] * u[t - 1]
    return y[:, None]


def _model(rng):
    recs = []
    for L in (1.0, 3.0):
        u = L * rng.standard_normal(3000)
        recs.append((u, _arx(u)))
    return fit_levels(recs, fs=100.0, lags=4, hidden=0)


def _target(rng, n=1500):
    u = 2.0 * rng.standard_normal(n)
    u[:50] = 0.0
    u[-50:] = 0.0
    return u[:, None], _arx(u)


def test_narx_frf_matches_the_system():
    m = _model(np.random.default_rng(0))
    f = np.linspace(0, 50, 21)
    z = np.exp(-2j * np.pi * f / 100.0)
    H_true = (0.5 + 0.3 * z) / (1 - 1.6 * z + 0.8 * z ** 2)
    H = narx_frf(m, f)[:, 0, 0]
    assert np.max(np.abs(H - H_true) / np.abs(H_true)) < 1e-6


def test_frf_drive_recovers_the_drive_of_a_linear_system():
    rng = np.random.default_rng(1)
    m = _model(rng)
    u, y = _target(rng)
    ud = frf_drive(lambda f: narx_frf(m, f), None, 100.0, y, reg=1e-8)
    assert np.sqrt(np.mean((_arx(ud) - y) ** 2)) / y.std() < 1e-3
    assert np.sqrt(np.mean((ud - u) ** 2)) / u.std() < 1e-3


def test_twr_converges_from_a_wrong_frf():
    rng = np.random.default_rng(2)
    m = _model(rng)
    _, y = _target(rng)
    H = lambda f: 1.3 * narx_frf(m, f)       # noqa: E731, 30% too high
    h = twr_iterate(_arx, H, None, 100.0, y, iters=4, gain=1.0, reg=1e-8)
    e = h.nrmse[:, 0]
    assert e[0] > 0.2 and e[-1] < 0.01 and np.all(np.diff(e) < 0)


def test_sequential_drive_inverts_a_feedthrough_model():
    rng = np.random.default_rng(3)
    m = _model(rng)
    u, y = _target(rng)
    us = sequential_drive(m, y)
    assert np.sqrt(np.mean((us[10:] - u[10:]) ** 2)) / u.std() < 1e-3


def test_solve_drive_through_a_network():
    pytest.importorskip('sklearn.cluster')
    pytest.importorskip('torch')
    from cva_inverse import solve_drive
    rng = np.random.default_rng(4)
    recs = []
    for L in (0.5, 1.0):
        u = L * rng.standard_normal(1500)
        y = _arx(u)
        recs.append((u, y + 0.2 * y ** 3 / (1 + y ** 2)))
    net = fit_levels(recs, fs=100.0, lags=4, hidden=16, epochs=5,
                     steps=1)
    u = 0.7 * rng.standard_normal(600)
    u[:20] = 0.0
    y = _arx(u)
    target = y + 0.2 * y ** 3 / (1 + y ** 2)
    u0 = frf_drive(lambda f: narx_frf(net, f), None, 100.0, target)
    sol = solve_drive(net, target, u_init=u0, window=40, iters=30,
                      optimizer='lbfgs', u_limit=4.0)
    start = np.sqrt(np.mean((net.free_run(u0, target, [4], 596)[0]
                             - target[4:]) ** 2))
    end = np.sqrt(np.mean((sol.pred[4:] - target[4:]) ** 2))
    assert sol.u.shape == (600, 1) and end < start
