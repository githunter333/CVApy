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
