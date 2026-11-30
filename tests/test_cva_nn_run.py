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
