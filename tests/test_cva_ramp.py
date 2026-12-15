"""Level ramp and best-fit control tools (cva_ramp)."""
import numpy as np
import pytest
from scipy.signal import welch

from cva_inverse import narx_frf
from cva_ramp import (asd_drive, asd_errors, cpsd_drive, realize,
                      reachable_waveform, response_cpsd)
from cva_replicate import fit_levels
from cva_sim import MimoChain

FS = 64.0


def _drive(n, seed):
    u = np.random.default_rng(seed).standard_normal((n, 2))
    return u / u.std(0)


@pytest.fixture(scope='module')
def lin():
    s = MimoChain(fs=FS)
    u = 0.3 * _drive(4096, 1)
    return s, fit_levels([(u, s.run(u))], FS, lags=8, hidden=0)


def test_chain_is_linear_without_beta_and_not_with_it():
    u = _drive(1024, 2)
    a = MimoChain(fs=FS).run(u)
    b = MimoChain(fs=FS).run(2 * u)
    assert np.allclose(2 * a, b)
    c = MimoChain(fs=FS, beta=5.25e7).run(2 * u)
    assert np.abs(c - b).max() > 0.05 * np.abs(b).max()


def test_reachable_waveform_of_a_reachable_target(lin):
    s, m = lin
    u = _drive(1024, 3)
    u[:64] = 0
    u[-64:] = 0
    y = s.run(u)
    yr, _ = reachable_waveform(lambda f: narx_frf(m, f), FS, y, reg=1e-6)
    sl = slice(100, 900)
    assert np.sqrt(((yr - y)[sl] ** 2).mean()) < 0.02 * y.std()


def test_realize_gives_the_asked_cpsd():
    N = 2 ** 15
    f = np.fft.rfftfreq(N, 1 / FS)
    S = np.zeros((len(f), 2, 2), complex)
    band = (f > 2) & (f < 20)
    S[band] = np.array([[1.0, 0.5j], [-0.5j, 2.0]])
    u = realize(S, FS, N, seed=0)
    fw, P = welch(u, FS, nperseg=512, axis=0)
    m = (fw > 4) & (fw < 18)
    assert np.allclose(P[m].mean(0), [1.0, 2.0], rtol=0.1)


def test_asd_fit_beats_full_cpsd_pinv_with_fewer_drives(lin):
    _, m = lin
    f = np.linspace(2, 16, 200)
    Hf = narx_frf(m, f)
    asd = np.ones((len(f), 4))
    Syy = np.zeros((len(f), 4, 4), complex)
    Syy[:, range(4), range(4)] = 1.0
    got = {}
    for k, S in (('cpsd', cpsd_drive(Hf, Syy)), ('asd', asd_drive(Hf, asd))):
        A = np.real(np.einsum('fii->fi', response_cpsd(Hf, S)))
        got[k] = asd_errors(A, asd)[1].mean()
    assert got['asd'] < 0.6 * got['cpsd']


def test_asd_fit_is_exact_when_square(lin):
    _, m = lin
    f = np.linspace(3, 15, 40)
    Hf = narx_frf(m, f)[:, [0, 3], :]           # 2 controls, 2 drives
    asd = np.ones((len(f), 2))
    S = asd_drive(Hf, asd)
    A = np.real(np.einsum('fii->fi', response_cpsd(Hf, S)))
    assert asd_errors(A, asd)[1].max() < 0.05


def test_update_network_keeps_the_linear_part():
    pytest.importorskip('torch')
    from cva_ramp import update_network
    s = MimoChain(fs=FS, beta=5.25e7)
    u = 0.25 * _drive(2048, 4)
    rec = (u, s.run(u))
    net = fit_levels([rec], FS, lags=4, hidden=8, epochs=2, steps=1)
    A = net.A.copy()
    p0 = net.predict(np.ones((3, net.x_mean.size)))
    update_network(net, [rec], epochs=0, steps=1)
    # rescaling the output leaves the network unchanged
    assert np.allclose(net.predict(np.ones((3, net.x_mean.size))), p0)
    u2 = 1.0 * _drive(2048, 5)
    update_network(net, [rec, (u2, s.run(u2))], epochs=2, steps=1)
    assert np.array_equal(net.A, A)
