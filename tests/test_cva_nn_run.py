"""The network presented as a run: its windows must carry the network's
local models in the form the sweep's later stages expect."""
import numpy as np
import pytest

# scikit-learn before PyTorch (see test_cva_nn)
import sklearn.cluster  # noqa: F401,E402
pytest.importorskip('torch')

import matplotlib                                    # noqa: E402
matplotlib.use('Agg')
from matplotlib.figure import Figure                 # noqa: E402

import cva_plotting                                  # noqa: E402
from cva_nn_run import NetworkRun, fit_and_linearise, fit_in_subprocess  # noqa: E402
from cva_phi_cluster import CVAPhiCluster            # noqa: E402
from cva_run import CVAConfig                        # noqa: E402
from test_cva_nn import FS, _simulate                # noqa: E402

SETTINGS = dict(lags=3, hidden=24, layers=2, epochs=4, tune_epochs=3,
                steps=4, stride=200, average=400, horizons=(1, 5, 20),
                trace_len=30, n_traces=6)


@pytest.fixture(scope='module')
def fitted():
    u, y = _simulate(9000)
    res, _ = fit_and_linearise(u, y, FS, verbose=False, **SETTINGS)
    t = np.arange(len(y)) / FS
    run = NetworkRun.from_result(res, t, u, y, FS,
                                 base_cfg=CVAConfig(freq_max=FS / 2),
                                 verbose=False)
    return u, y, res, run


def test_windows_hold_the_companion_model(fitted):
    u, y, res, run = fitted
    L, n_out = 3, 2
    assert len(run.windows) == len(res['kws']) > 10
    w = run.windows[len(run.windows) // 2]
    assert w.rank == n_out * L and w.Phi.shape == (6, 6)
    # the state is the stored history, newest sample first
    x = w.Jnow @ np.concatenate([run.past_db[w.window_idx],
                                 run.inputd[w.sample_idx]])
    k = w.window_idx
    assert np.allclose(x, np.concatenate([y[k + 2], y[k + 1], y[k]]))
    # lower rows shift the history down; the top rows are the slopes
    assert np.allclose(w.Phi[n_out:, :4], np.eye(4))
    assert np.allclose(w.Phi[:n_out], res['slopes'][len(run.windows) // 2])
    # neighbours are the samples around the window, and their next states
    assert np.allclose(w.spast[0], np.concatenate(
        [y[w.indpast[0] + 2], y[w.indpast[0] + 1], y[w.indpast[0]]]))
    assert np.allclose(w.sfuture[:, n_out:], w.spast[:, :4])


def test_later_stages_find_the_systems_modes(fitted):
    u, y, res, run = fitted
    cva_plotting.set_show(False)
    run.eigenvalue_significance()
    cl = CVAPhiCluster(run, f_min=5.0, f_max=FS / 2)
    cl.fit()
    # the linear model's lightly damped poles, from its own slopes
    Ac = np.zeros((6, 6))
    Ac[2:, :4] = np.eye(4)
    Ac[:2] = res['slopes_lin']
    lam = np.linalg.eigvals(Ac)
    lam = lam[np.imag(lam) > 0]
    f = np.abs(np.log(lam)) * FS / (2 * np.pi)
    z = -np.real(np.log(lam)) / np.abs(np.log(lam))
    for f0 in f[z < 0.1]:
        assert np.min(np.abs(cl.ref_freq - f0)) < 0.02 * f0
    hist = cl.modal_history()
    ok = np.isfinite(hist['fitted']).all(axis=1)
    # the state is the measured history, so the fit is exact
    assert np.allclose(hist['fitted'][ok], hist['measured'][ok], atol=1e-6
                       * np.abs(y).max())
    fig = run.plot_iterated_prediction(channel=1)
    assert isinstance(fig, Figure)
    assert 'network' in run.describe()


def test_the_fit_runs_in_a_separate_process():
    u, y = _simulate(3000)
    lines = []
    res = fit_in_subprocess(u, y, FS, on_line=lines.append,
                            **{**SETTINGS, 'epochs': 2, 'tune_epochs': 1})
    assert res['slopes'].shape[1:] == (2, 6)
    assert any('Network fit done' in ln for ln in lines)
    with pytest.raises(InterruptedError):
        fit_in_subprocess(u, y, FS, on_line=lambda ln: None,
                          stop=lambda: True, **SETTINGS)


def test_transient_is_fitted_whole_and_tested_by_one_free_run():
    from test_cva_nn import _ring
    u = np.zeros(4000)
    u[5:8] = 1e6
    _, y = _ring(u)
    for free in (False, True):
        uu, yy = (u, y) if not free else (u[20:], y[20:])
        res, _ = fit_and_linearise(uu, yy, FS, verbose=False, transient=True,
                                   response_only=free,
                                   **{**SETTINGS, 'stride': 100,
                                      'average': 300})
        N = len(yy)
        assert int(res['n_fit']) == N and int(res['test_from']) == 0
        assert int(res['transient']) == 1 and int(res['response_only']) == free
        assert res['whole_lin'].shape == (N - 3, 2)
        # a linear system: the linear model follows the whole decay, and the
        # network must not spoil it
        assert res['whole_lin_err'] < 0.02
        assert res['whole_net_err'] < 0.2
        run = NetworkRun.from_result(res, np.arange(N) / FS, uu, yy, FS,
                                     base_cfg=CVAConfig(freq_max=FS / 2),
                                     verbose=False)
        said = run.describe()
        assert 'whole window' in said
        assert ('responses only' in said) == free
        assert isinstance(run.plot_iterated_prediction(dpi=50), Figure)


def test_far_lags_reach_further_back_and_still_make_a_run():
    from test_cva_nn import _ring
    u = np.zeros(4000)
    u[5:8] = 1e6
    _, y = _ring(u)
    yy = y[20:]
    res, _ = fit_and_linearise(None, yy, FS, verbose=False, transient=True,
                               response_only=True, far_lags=(7, 12),
                               **{**SETTINGS, 'stride': 100, 'average': 300})
    assert list(res['delays']) == [1, 2, 3, 7, 12]
    # 'lags' in the result is the reach; the slopes cover every sample back
    assert int(res['lags']) == 12
    assert res['slopes'].shape[1:] == (2, 2 * 12)
    assert not res['slopes'][:, :, 2 * 3:2 * 6].any()
    assert res['whole_lin_err'] < 0.02
    N = len(yy)
    run = NetworkRun.from_result(res, np.arange(N) / FS, np.zeros(N), yy, FS,
                                 base_cfg=CVAConfig(freq_max=FS / 2),
                                 verbose=False)
    assert '5 lags at 1, 2, 3, 7, 12 samples back' in run.describe()
    assert isinstance(run.plot_iterated_prediction(dpi=50), Figure)
    # without far lags nothing changes
    plain, _ = fit_and_linearise(None, yy, FS, verbose=False, transient=True,
                                 response_only=True,
                                 **{**SETTINGS, 'stride': 100, 'average': 300})
    assert list(plain['delays']) == [1, 2, 3] and int(plain['lags']) == 3


def test_a_pair_is_a_second_model_on_a_decimated_copy():
    from cva_nn_run import decimated, split_pair
    from test_cva_nn import _ring
    u = np.zeros(6000)
    u[5:8] = 1e6
    _, y = _ring(u)
    yy = y[20:]
    N, q = len(yy), 2
    t = np.arange(N) / FS
    # the decimated copy: every q-th sample, less the ends
    td, ud, yd = decimated(t, np.zeros((N, 0)), yy, q)
    assert len(td) == len(yd) == -(-N // q) - 40 and ud.shape == (len(yd), 0)
    assert np.allclose(td, t[::q][20:-20])
    assert np.abs(yd - yy[::q][20:-20]).max() < 0.02 * np.abs(yy).max()
    lines = []
    both = fit_in_subprocess(np.zeros(N), yy, FS,
                             on_line=lines.append, transient=True,
                             response_only=True, slow_decimate=q,
                             slow_lags=4,
                             **{**SETTINGS, 'stride': 100, 'average': 300})
    res, slow = split_pair(both)
    assert any('decimated by 2 to 500 Hz' in ln for ln in lines)
    assert int(res['lags']) == 3 and 'decimate' not in res
    assert int(slow['lags']) == 4 and int(slow['decimate']) == q
    assert float(slow['fs']) == FS / q
    assert int(slow['stride']) == 50 and int(slow['average']) == 150
    assert slow['slopes'].shape[1:] == (2, 2 * 4)
    assert slow['whole_lin_err'] < 0.05
    runs = [NetworkRun.from_result(r, tt, np.zeros(len(d)), d, f,
                                   base_cfg=CVAConfig(freq_max=f / 2),
                                   verbose=False)
            for r, tt, d, f in ((res, t, yy, FS), (slow, td, yd, FS / q))]
    assert 'slow model of a pair' not in runs[0].describe()
    assert 'decimated by 2 to 500 Hz' in runs[1].describe()
    assert isinstance(runs[1].plot_iterated_prediction(dpi=50), Figure)

    # both models give the system's lowest mode at the same frequency
    def lowest(run):
        w = run.windows[len(run.windows) // 2]
        sp = np.log(w.eigenvalues[np.imag(w.eigenvalues) > 0]) * run.fs
        f, z = np.abs(sp) / 2 / np.pi, -np.real(sp) / np.abs(sp)
        return f[z < 0.1].min()
    assert abs(lowest(runs[0]) - lowest(runs[1])) < 0.01 * lowest(runs[0])
    # one model is what a fit without the option still gives
    assert split_pair(res)[1] is None


def test_the_slow_model_of_a_pair_sees_a_measured_input_ahead():
    from cva_nn_run import decimated, fit_pair
    u, y = _simulate(8000)
    kw = dict(slow_decimate=2, slow_lags=8,
              **{**SETTINGS, 'epochs': 2, 'tune_epochs': 1})
    _, _, slow, _ = fit_pair(u, y, FS, verbose=False, **kw)
    # half the slow model's lags unless set
    assert int(slow['lead']) == 4
    t = np.arange(len(y)) / FS
    td, ud, yd = decimated(t, u, y, 2, lead=4)
    plain = decimated(t, u, y, 2)
    assert np.allclose(ud, plain[1][4:]) and np.allclose(yd, plain[2][:-4])
    assert np.allclose(td, plain[0][:-4])
    # a linear system: with the lead the linear model runs free on it
    assert slow['err_lin'][-1] < 0.2
    run = NetworkRun.from_result(slow, td, ud, yd, FS / 2,
                                 base_cfg=CVAConfig(freq_max=FS / 4),
                                 verbose=False)
    assert 'input seen 4 samples ahead' in run.describe()
    # without it the model of the decimated samples is unstable
    _, _, bad, _ = fit_pair(u, y, FS, verbose=False, slow_lead=0, **kw)
    assert int(bad['lead']) == 0 and bad['err_lin'][-1] > 10
    # a responses-only pair has no input to lead
    _, _, free, _ = fit_pair(None, y, FS, verbose=False, response_only=True,
                             **kw)
    assert int(free['lead']) == 0


def test_record_of_responses_only_gets_an_assumed_impulse(tmp_path):
    import cva_record
    y = np.zeros((600, 2))
    t = np.arange(600) / FS
    y[100:] = np.exp(-5 * t[:500])[:, None] * np.sin(
        2 * np.pi * 40 * t[:500])[:, None] * [1.0, -0.5]
    y[100:] += 0.3 * np.exp(-5 * t[:500])[:, None]      # starts with a jump
    u = cva_record.assumed_impulse(y)
    assert u.shape == (600, 1) and u.sum() == 1 and u[99, 0] == 1
    # a record that starts in the ringdown: impulse at the first sample
    assert np.argmax(cva_record.assumed_impulse(y[100:])[:, 0]) < 5

    path = tmp_path / 'ringdown.txt'
    np.savetxt(path, np.column_stack([t, y]), header='time a b', comments='')
    info = cva_record.sniff_record(path)
    spec = cva_record.default_spec(info)
    spec.in_cols, spec.out_cols = [], [c for c in range(info.n_col)
                                       if c != info.time_col]
    time, inputd, datout, meta = cva_record.load_signals(spec)
    assert meta['assumed_impulse'] and meta['in_names'] == ['assumed impulse']
    assert datout.shape == (600, 2) and int(np.argmax(inputd[:, 0])) == 99
    # a file with one data column can only be a response
    np.savetxt(path, np.column_stack([t, y[:, 0]]), header='time a',
               comments='')
    one = cva_record.default_spec(cva_record.sniff_record(path))
    assert one.in_cols == [] and len(one.out_cols) == 1


def test_local_models_are_read_by_secant_fit_unless_asked():
    u, y = _simulate(5000, cubic=3e7, seed=1)
    res = fit_and_linearise(u, y, FS, verbose=False,
                            **{**SETTINGS, 'stride': 100, 'average': 300})[0]
    assert str(res['reading']) == 'secant'
    tan = fit_and_linearise(u, y, FS, verbose=False,
                            **{**SETTINGS, 'stride': 100, 'average': 300,
                               'reading': 'tangent'})[0]
    assert str(tan['reading']) == 'tangent'
    assert res['slopes'].shape == tan['slopes'].shape
    assert not np.allclose(res['slopes'], tan['slopes'])
    # a span too short for the secant fit falls back
    short = fit_and_linearise(u, y, FS, verbose=False,
                              **{**SETTINGS, 'stride': 100, 'average': 20})[0]
    assert str(short['reading']) == 'tangent'
    with pytest.raises(ValueError):
        fit_and_linearise(u, y, FS, verbose=False,
                          **{**SETTINGS, 'reading': 'chord'})
