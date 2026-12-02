"""The network fit: it must equal the linear model on a linear system, give
that system's poles when linearised, and beat the linear model where the
system is not linear."""
import numpy as np
import pytest

# scikit-learn before PyTorch: each brings its own OpenMP library, and the
# process aborts in scikit-learn's clustering if PyTorch's was loaded first
import sklearn.cluster  # noqa: F401,E402
torch = pytest.importorskip('torch')

from cva_nn import NarxModel, regressors, track   # noqa: E402

FS = 1000.0


def _simulate(n, cubic=0.0, seed=0):
    """Two masses in a chain, base force on the first, accelerations out.
    cubic adds a hardening spring between the masses."""
    rng = np.random.default_rng(seed)
    k1, k2, c = (2 * np.pi * 60) ** 2, (2 * np.pi * 90) ** 2, 8.0
    dt, sub = 1 / FS, 20
    x, v = np.zeros(2), np.zeros(2)
    u = rng.standard_normal(n) * 2e4
    y = np.empty((n, 2))

    def acc(x, v, f):
        d = x[1] - x[0]
        fs_ = k2 * d + cubic * d ** 3
        return np.array([f - k1 * x[0] - c * v[0] + fs_ + c * (v[1] - v[0]),
                         -fs_ - c * (v[1] - v[0])])
    for i in range(n):
        for _ in range(sub):
            a = acc(x, v, u[i])
            v = v + a * dt / sub
            x = x + v * dt / sub
        y[i] = acc(x, v, u[i])
    return u, y


def test_regressors_layout():
    u = np.arange(10.0)
    y = np.column_stack([np.arange(10.0) * 10, np.arange(10.0) * 100])
    X, Y, tgt = regressors(u, y, 2)
    assert X.shape == (8, 2 * 2 + 3) and tgt[0] == 2
    # first row predicts sample 2 from y(1), y(0), u(2), u(1), u(0)
    assert list(X[0]) == [10, 100, 0, 0, 2, 1, 0]
    assert list(Y[0]) == [20, 200]


def test_linear_system_gives_its_poles_and_the_network_adds_nothing():
    u, y = _simulate(12000)
    lin = NarxModel.fit(u[:8000], y[:8000], FS, lags=3, hidden=0)
    net = NarxModel.fit(u[:8000], y[:8000], FS, lags=3, hidden=32,
                        layers=2, epochs=8)
    ut, yt = u[8000:], y[8000:]
    assert lin.one_step_error(ut, yt).max() < 1e-3
    el, _ = lin.free_run_error(ut, yt, [200])
    en, _ = net.free_run_error(ut, yt, [200])
    assert el[0] < 0.05 and en[0] < 2 * el[0] + 0.01
    at = np.arange(100, 3900, 400)
    ml = lin.local_modes(ut, yt, at[:1])[0]
    lightly = ml['freq'][ml['zeta'] < 0.1]
    assert len(lightly) >= 2
    F, Z, S = track(net.local_modes(ut, yt, at), lightly[:2])
    assert np.isfinite(F).all()
    assert np.nanstd(F, axis=0).max() < 0.5       # same poles everywhere
    assert np.allclose(np.nanmedian(F, axis=0), lightly[:2], rtol=5e-3)
    assert np.allclose(np.linalg.norm(S, axis=2), 1.0)
    # averaging the slopes changes nothing for a linear system
    Fa, _, _ = track(net.local_modes(ut, yt, at, average=200), lightly[:2])
    assert np.allclose(np.nanmedian(Fa, axis=0), lightly[:2], rtol=5e-3)


def test_network_beats_the_linear_model_on_a_cubic_spring():
    u, y = _simulate(16000, cubic=3e7, seed=1)
    lin = NarxModel.fit(u[:12000], y[:12000], FS, lags=3, hidden=0)
    net = NarxModel.fit(u[:12000], y[:12000], FS, lags=3, hidden=48,
                        layers=2, epochs=40)
    ut, yt = u[12000:], y[12000:]
    assert net.one_step_error(ut, yt).mean() < 0.8 * \
        lin.one_step_error(ut, yt).mean()
    # the linearised network moves from point to point; the linear model
    # does not
    at = np.arange(50, 3900, 50)
    assert np.ptp(net.local_slopes(ut, yt, at), axis=0).max() > 1e-3
    assert np.ptp(lin.local_slopes(ut, yt, at), axis=0).max() < 1e-12


def test_tuning_over_several_steps_lowers_the_error_over_those_steps():
    u, y = _simulate(16000, cubic=3e7, seed=1)
    net = NarxModel.fit(u[:12000], y[:12000], FS, lags=3, hidden=48,
                        layers=2, epochs=40)
    ut, yt = u[12000:], y[12000:]
    before, _ = net.free_run_error(ut, yt, [5], every=5)
    start, best = net.tune(u[:12000], y[:12000], 5, epochs=10)
    # the network kept is never worse than the start on the held-out part
    assert best <= start
    after, _ = net.free_run_error(ut, yt, [5], every=5)
    print(f'held out {start:.3e} -> {best:.3e}; '
          f'test at 5 steps {before[0]:.4f} -> {after[0]:.4f}')
    assert best < start
    assert after[0] < before[0]
    # fit(steps=...) is the same thing in one call
    both = NarxModel.fit(u[:12000], y[:12000], FS, lags=3, hidden=48,
                         layers=2, epochs=40, steps=5, tune_epochs=10)
    assert np.allclose(both.predict(regressors(ut, yt, 3)[0]),
                       net.predict(regressors(ut, yt, 3)[0]))


def test_tuning_that_gains_nothing_keeps_the_network():
    u, y = _simulate(6000)
    net = NarxModel.fit(u, y, FS, lags=3, hidden=16, layers=1, epochs=4)
    X = regressors(u, y, 3)[0]
    p0 = net.predict(X)
    # a step size this large cannot improve on the start, nor can the retry
    start, best = net.tune(u, y, 4, epochs=2, lr=10.0, retry=2.0)
    assert best <= start
    if best == start:
        assert np.array_equal(net.predict(X), p0)
    lin = NarxModel.fit(u, y, FS, lags=3, hidden=0)
    with pytest.raises(ValueError):
        lin.tune(u, y, 4)


def test_a_model_with_no_input_fits_a_free_decay():
    # ring the linear system with a short pulse, then leave it alone
    u, y = _simulate(3000)
    u2 = np.zeros(3000)
    u2[5:8] = 1e6
    _, y2 = _ring(u2)
    y2 = y2[20:]                                # after the pulse
    for no_input in (None, np.zeros((len(y2), 0))):
        lin = NarxModel.fit(no_input, y2, FS, lags=3, hidden=0)
        assert lin.n_in == 0 and lin.A.shape == (2, 6)
        assert lin.one_step_error(no_input, y2).max() < 1e-3
        # one run from the first samples to the end follows the decay
        run = lin.free_run(no_input, y2, [3], len(y2) - 3)[0]
        assert np.abs(run - y2[3:]).max() < 0.05 * np.abs(y2).max()
    net = NarxModel.fit(None, y2, FS, lags=3, hidden=16, layers=1, epochs=3,
                        steps=3, tune_epochs=2, holdout='spread')
    assert net.local_slopes(None, y2, [50, 500]).shape == (2, 2, 6)


def test_spaced_delays_give_the_same_poles_with_fewer_coefficients():
    u, y = _simulate(8000)
    X, Y, tgt = regressors(u, y, 3, delays=(1, 2, 6))
    assert tgt[0] == 6 and X.shape[1] == 2 * 3 + 4
    # responses 1, 2 and 6 back, then the input now and 1, 2 and 6 back
    assert np.array_equal(X[0, :6], np.r_[y[5], y[4], y[0]])
    assert list(X[0, 6:]) == [u[6], u[5], u[4], u[0]]
    full = NarxModel.fit(u, y, FS, lags=3, hidden=0)
    assert full.taps == (1, 2, 3) and full.reach == 3
    lin = NarxModel.fit(u, y, FS, lags=3, hidden=0, delays=(1, 2, 3, 7))
    assert lin.lags == 4 and lin.reach == 7 and lin.A.shape == (2, 8 + 5)
    assert lin.one_step_error(u, y).max() < 1e-3
    assert lin.free_run_error(u, y, [200])[0][0] < 0.05
    # the companion form covers all 7 samples back; the system's two modes
    # are among its poles
    J = lin.local_slopes(u, y, [100])
    assert J.shape == (1, 2, 8) and lin.full_slopes(J).shape == (1, 2, 14)
    ref = full.local_modes(u, y, [100])[0]
    ref = ref['freq'][ref['zeta'] < 0.1][:2]
    F, _, _ = track(lin.local_modes(u, y, [100]), ref, tol=0.01)
    assert np.allclose(F[0], ref, rtol=5e-3)
    net = NarxModel.fit(u, y, FS, lags=3, hidden=16, layers=1, epochs=3,
                        steps=3, tune_epochs=2, delays=(1, 2, 3, 7))
    assert net.free_run(u, y, [50, 500], 20).shape == (2, 20, 2)
    assert net.averaged_slopes(u, y, [200, 900], 50).shape == (2, 2, 8)


def test_held_out_rows_are_spread_along_a_transient():
    from cva_nn import _held_out
    end, spread = _held_out(2000), _held_out(2000, 'spread')
    assert end.sum() == spread.sum() == 200
    assert end[-200:].all() and not end[:-200].any()
    # some of every tenth of the record is held out, not just its end
    assert all(spread[i:i + 200].any() for i in range(0, 2000, 200))


def _ring(u):
    """_simulate's linear system driven by a given force."""
    k1, k2, c = (2 * np.pi * 60) ** 2, (2 * np.pi * 90) ** 2, 8.0
    dt, sub = 1 / FS, 20
    x, v = np.zeros(2), np.zeros(2)
    y = np.empty((len(u), 2))

    def acc(x, v, f):
        d = x[1] - x[0]
        return np.array([f - k1 * x[0] - c * v[0] + k2 * d + c * (v[1] - v[0]),
                         -k2 * d - c * (v[1] - v[0])])
    for i in range(len(u)):
        for _ in range(sub):
            a = acc(x, v, u[i])
            v = v + a * dt / sub
            x = x + v * dt / sub
        y[i] = acc(x, v, u[i])
    return u, y


def _softening_ringdown(n=3600, fs=1250.0, f0=98.0, zeta=0.002, soft=0.06):
    """One mass on a spring that softens with amplitude, released from
    rest at unit displacement. Returns the response and the frequency of
    its oscillation from zero crossings in a window about each sample of
    `at`."""
    w0, sub = 2 * np.pi * f0, 20
    dt = 1 / fs / sub

    def acc(x, v):
        return -w0 ** 2 * (1 - soft * x * x) * x - 2 * zeta * w0 * v
    x, v, out = 1.0, 0.0, np.empty(n)
    for i in range(n):
        for _ in range(sub):
            k1x, k1v = v, acc(x, v)
            k2x, k2v = v + .5 * dt * k1v, acc(x + .5 * dt * k1x,
                                              v + .5 * dt * k1v)
            k3x, k3v = v + .5 * dt * k2v, acc(x + .5 * dt * k2x,
                                              v + .5 * dt * k2v)
            k4x, k4v = v + dt * k3v, acc(x + dt * k3x, v + dt * k3v)
            x += dt * (k1x + 2 * k2x + 2 * k3x + k4x) / 6
            v += dt * (k1v + 2 * k2v + 2 * k3v + k4v) / 6
        out[i] = x
    return out, fs


def test_the_secant_model_gives_the_frequency_the_response_oscillates_at():
    x, fs = _softening_ringdown()
    y = (x + 1e-3 * np.random.default_rng(0).standard_normal(len(x)))[:, None]
    net = NarxModel.fit(None, y, fs, lags=4, hidden=64, layers=2, epochs=120,
                        steps=10, tune_epochs=15, holdout='spread')
    W, at = 240, np.array([240, 500, 800, 1200])
    true = []
    for c in at:
        s = x[c - W // 2:c + W // 2]
        k = np.nonzero((s[:-1] < 0) & (s[1:] >= 0))[0]
        tz = k + s[k] / (s[k] - s[k + 1])
        true.append(fs * (len(tz) - 1) / (tz[-1] - tz[0]))
    true = np.array(true)
    assert true[-1] - true[0] > 0.8             # it softens with amplitude

    def freq(method):
        ms = net.local_modes(None, y, at, average=W, method=method)
        return np.array([m['freq'][np.argmin(abs(m['freq'] - 98))]
                         for m in ms])
    sec, tan = freq('secant'), freq('tangent')
    print('true', true.round(2), 'secant', sec.round(2), 'tangent',
          tan.round(2))
    assert np.abs(sec - true).max() < 0.25
    # averaged slopes overstate the shift at the highest amplitude
    assert true[0] - tan[0] > 2 * abs(true[0] - sec[0])
    assert net.secant_slopes(None, y, at, W).shape == (4, 1, 4)
    with pytest.raises(ValueError):
        net.local_modes(None, y, at, method='secant')       # needs a span
    with pytest.raises(ValueError):
        net.local_modes(None, y, at, average=W, method='chord')


def test_errors_can_be_weighed_by_the_level_of_the_response():
    from cva_nn import _level_weight
    u2 = np.zeros(3000)
    u2[5:8] = 1e6
    _, y = _ring(u2)
    y = y[20:]
    w = _level_weight(y, 'level')
    assert _level_weight(y, None) is None
    assert np.isclose(np.mean(w ** 2), 1.0)
    assert w[-200:].mean() > 3 * w[:200].mean()     # the quiet tail counts
    # a linear decay has the same poles however the errors are weighed
    a = NarxModel.fit(None, y, FS, lags=3, hidden=0)
    b = NarxModel.fit(None, y, FS, lags=3, hidden=0, weight='level')
    fa = a.local_modes(None, y, [100])[0]['freq']
    fb = b.local_modes(None, y, [100])[0]['freq']
    assert np.allclose(np.sort(fa)[:2], np.sort(fb)[:2], rtol=2e-3)
    net = NarxModel.fit(None, y, FS, lags=3, hidden=16, layers=1, epochs=3,
                        steps=3, tune_epochs=2, holdout='spread',
                        weight='level')
    assert net.weight == 'level' and np.isfinite(net.predict(
        regressors(None, y, 3)[0])).all()
    with pytest.raises(ValueError):
        NarxModel.fit(None, y, FS, lags=3, hidden=0, weight=np.ones(5))
    with pytest.raises(ValueError):
        NarxModel.fit(None, y, FS, lags=3, hidden=0, weight='loud')


def test_scale_free_network_behaves_alike_at_every_level(tmp_path):
    """With scale_free and no level input, the network's part of the
    prediction scales with what it is given, and the model can be saved."""
    import pickle
    u, y = _simulate(3000, cubic=3e7, seed=2)
    m = NarxModel.fit(u, y, 1000.0, lags=3, hidden=16, layers=2, epochs=3,
                      scale_free=1e-3, level_input=False)
    x = torch.randn(5, m.A.shape[1], dtype=torch.float64)
    with torch.no_grad():
        a, b = m.net(x), m.net(10 * x)
    assert np.allclose(b.numpy(), 10 * a.numpy(), rtol=1e-3, atol=1e-9)
    f = tmp_path / 'm.pkl'
    pickle.dump(m, open(f, 'wb'))
    m2 = pickle.load(open(f, 'rb'))
    X = regressors(u, y, 3)[0][:50]
    assert np.allclose(m.predict(X), m2.predict(X))
    # with the level input the network is given one more number
    m3 = NarxModel.fit(u, y, 1000.0, lags=3, hidden=16, layers=2, epochs=2,
                       scale_free=0.02)
    assert m3.net.core[0].in_features == m.net.core[0].in_features + 1
