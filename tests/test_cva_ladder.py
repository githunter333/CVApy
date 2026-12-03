"""The ladder: runs at halved sample rates agree on the true poles of a
record with a slow and a fast mode, and on nothing else."""
import numpy as np
import pytest

from cva_ladder import ladder, consensus, tracks, plot_ladder, rung_factors

FS = 2000.0


def _decay(n=24000, noise=1e-4):
    """Two responses: 8 Hz in phase, 150 Hz in opposition."""
    t = np.arange(n) / FS

    def mode(f, z, ph):
        return (np.exp(-z * 2 * np.pi * f * t)
                * np.sin(2 * np.pi * f * np.sqrt(1 - z * z) * t + ph))
    y = (np.outer(mode(8, 0.005, 0.3), [1, 1])
         + 0.5 * np.outer(mode(150, 0.002, 1.0), [1, -1]))
    return y + noise * np.random.default_rng(0).standard_normal(y.shape)


def test_rungs_halve_while_the_record_is_long_enough():
    assert rung_factors(24000, (3, 4), 240) == [1, 2, 4, 8, 16]
    assert rung_factors(900, (3,), 240) == []


def test_each_rung_keeps_its_own_band():
    lad = ladder(None, _decay(6000), FS, lags=(3,), n_times=10)
    assert [r['fs'] for r in lad['runs']] == [2000, 1000, 500]
    # 5 to 20 samples per cycle; the top rung reaches up to 2.5
    assert lad['runs'][0]['band'] == (100, 800)
    assert lad['runs'][1]['band'] == (50, 200)
    # a slow rung has no window at the ends of the record
    assert lad['runs'][2]['modes'][0] is None


def test_the_runs_agree_on_the_slow_and_the_fast_mode():
    lad = ladder(None, _decay(), FS)
    con = consensus(lad)
    trk = tracks(con)
    assert len(trk) == 2
    slow, fast = trk
    assert np.allclose(slow['freq'], 8.0, atol=0.02)
    assert np.allclose(slow['zeta'], 0.005, atol=5e-4)
    assert abs(np.median(fast['freq']) - 150.0) < 0.1
    assert abs(fast['zeta'][:10].mean() - 0.002) < 3e-4
    # the slow mode is seen only by the low rungs, the fast by the high
    assert np.all(slow['of'] == 2) and np.median(fast['of']) == 4
    assert np.allclose(np.abs(slow['shape']), 2 ** -0.5, atol=0.01)
    assert np.real(slow['shape'][0] * slow['shape'][1]) > 0
    assert np.real(fast['shape'][0] * fast['shape'][1]) < 0
    # a pole of one run alone is not a consensus
    alone = consensus(lad, min_runs=1, agree=0.0)
    assert sum(len(c['freq']) for c in alone) \
        > sum(len(c['freq']) for c in con)


def test_the_display_is_drawn():
    import matplotlib
    matplotlib.use('Agg')
    lad = ladder(None, _decay(8000), FS, n_times=20)
    con = consensus(lad)
    fig = plot_ladder(lad, con, title='decay', channels=['a', 'b'])
    assert len(fig.axes) == 4


def test_a_measured_input_is_seen_ahead_on_the_decimated_rungs():
    rng = np.random.default_rng(1)
    n = 12000
    u = rng.standard_normal(n)
    # one mode at 40 Hz driven by u
    from scipy.signal import lfilter
    r, th = np.exp(-0.01 * 2 * np.pi * 40 / FS), 2 * np.pi * 40 / FS
    y = lfilter([0, 1.0], [1, -2 * r * np.cos(th), r * r], u)[:, None]
    lad = ladder(u, y, FS, lags=(4, 6), factors=(4, 8), n_times=20,
                 window=400)
    assert [run['lead'] for run in lad['runs']] == [2, 3, 2, 3]
    trk = tracks(consensus(lad))
    assert any(abs(np.median(t['freq']) - 40) < 0.5 for t in trk)


def test_the_network_ladder_agrees_with_the_linear_one():
    pytest.importorskip('torch')
    y = _decay(6000)
    lad = ladder(None, y, FS, lags=(3, 4), factors=(1, 2), n_times=12,
                 network=True, epochs=15, tune_epochs=4, hidden=16, layers=1)
    assert lad['network']
    trk = tracks(consensus(lad))
    assert any(abs(np.median(t['freq']) - 150) < 0.5 for t in trk)


def test_the_ladder_runs_in_a_child_process():
    from cva_ladder import describe, ladder_in_subprocess
    lines = []
    lad = ladder_in_subprocess(None, _decay(6000), FS, on_line=lines.append,
                               lags=(3,), n_times=10)
    assert len(lad['runs']) == 3 and sum('rung' in s for s in lines) == 3
    trk = tracks(consensus(lad, min_runs=1))
    said = describe(lad, trk)
    assert said[0].startswith('Ladder: 3 runs') and len(said) == len(trk) + 1
    with pytest.raises(InterruptedError):
        ladder_in_subprocess(None, _decay(6000), FS, on_line=lines.append,
                             stop=lambda: True, lags=(3,), n_times=10)


def _coupled_decay(n=32000, fs=4000.0, k=20.0, soft=0.03):
    """A slow mode that softens (its frequency lower while it is large) and
    a fast mode whose frequency follows the slow mode's motion: k Hz per
    unit."""
    t = np.arange(n) / fs
    a = np.exp(-0.4 * t)
    f1 = 20.0 * (1 - soft * a)
    q1 = a * np.sin(2 * np.pi * np.cumsum(f1) / fs)
    f2 = 300.0 + k * q1
    q2 = 2.0 * np.exp(-0.6 * t) * np.sin(2 * np.pi * np.cumsum(f2) / fs)
    y = np.outer(q1, [1, 1]) + np.outer(q2, [1, -1])
    return t, y + 1e-4 * np.random.default_rng(1).standard_normal(y.shape), fs


def test_softening_and_coupling_are_found():
    from cva_coupling import (amplitude_and_coupling, describe_amplitude,
                              plot_amplitude)
    import matplotlib
    matplotlib.use('Agg')
    t, y, fs = _coupled_decay()
    lad = ladder(None, y, fs, time=t)
    trk = tracks(consensus(lad))
    res = amplitude_and_coupling(t, y, fs, lad, trk)
    slow = min(res['modes'], key=lambda m: abs(m['freq'] - 20))
    assert abs(slow['freq'] - 20) < 1 and slow['clear']
    assert slow['rank'] < -0.9                  # softening
    assert -3.0 < slow['change'] < -1.0         # 3% at full amplitude
    pair = max((p for p in res['pairs'] if np.isfinite(p['r'])),
               key=lambda p: p['r'])
    assert abs(res['modes'][pair['fast']]['freq'] - 300) < 5
    assert res['modes'][pair['slow']] is slow
    assert pair['r'] > 0.95
    # Hz per unit of the slow signal, which is the two channels projected
    # on the unit shape: sqrt(2) times the motion
    assert abs(pair['gain'] - 20.0 / np.sqrt(2)) < 1.5
    assert min(abs(pair['phase']), abs(abs(pair['phase']) - 180)) < 10
    text = '\n'.join(describe_amplitude(res))
    assert 'softening' in text and 'coupled' in text
    fig = plot_amplitude(res, 'test')
    assert len(fig.axes) >= 5

    # no coupling in a record of two plain modes
    res0 = amplitude_and_coupling(np.arange(24000) / FS, _decay(), FS,
                                  *(lambda L: (L, tracks(consensus(L))))(
                                      ladder(None, _decay(), FS)))
    assert all(not (p['r'] >= 0.5 and p['swing'] >= 5e-4 * 150)
               for p in res0['pairs'] if np.isfinite(p['r']))


def _driven(k3, n=80000, fs=1000.0, seed=3):
    """One mass on a spring (40 Hz, 1% damping) with a cubic term, driven
    by random force whose level changes every two seconds. Returns time,
    force and acceleration."""
    rng = np.random.default_rng(seed)
    lev = np.repeat(rng.uniform(0.2, 2.0, n // 2000 + 1), 2000)[:n]
    u = lev * rng.standard_normal(n)
    w, z, sub = 2 * np.pi * 40.0, 0.01, 8
    h = 1.0 / fs / sub
    x = v = 0.0
    acc = np.zeros(n)
    for i in range(n):
        for _ in range(sub):
            a = u[i] - 2 * z * w * v - w * w * x - k3 * x ** 3
            v += h * a
            x += h * v
        acc[i] = a
    return np.arange(n) / fs, u, acc[:, None]


def test_hardening_is_found_in_a_driven_record_and_not_in_a_linear_one():
    from cva_coupling import amplitude_and_coupling, describe_amplitude
    out = {}
    for name, k3 in (('linear', 0.0), ('cubic', 1e12)):
        t, u, y = _driven(k3)
        lad = ladder(u, y, 1000.0, time=t)
        trk = tracks(consensus(lad))
        res = amplitude_and_coupling(t, y, 1000.0, lad, trk, u=u)
        assert res['kind'] == 'random'
        m = min(res['modes'], key=lambda m: abs(m['freq'] - 41))
        assert m['clear'] and abs(m['freq'] - 41) < 3
        out[name] = (m, '\n'.join(describe_amplitude(res)))
    lin, text = out['linear']
    assert abs(lin['change']) < 0.1 and 'hardening' not in text
    cub, text = out['cubic']
    assert cub['change'] > 0.5 and cub['slope'] > 5 * cub['slope_se']
    assert 'hardening' in text
    # frequency rises bin by bin, with one slip allowed
    assert (np.diff(cub['f']) > 0).sum() >= len(cub['f']) - 2
