"""Conditional Lyapunov exponent under a measured random force, on Duffing
oscillators whose true exponent is known from the variational equation."""
import numpy as np
import pytest

import cva_plotting
from cva_chaos import (PolyNarx, analyze_forced_chaos, conditional_lyapunov,
                       integrate, plot_chaos, replica_consistency)
from cva_sim import simulate_duffing

cva_plotting.set_show(False)

# double well driven hard enough to cross between the wells: chaotic
CHAOTIC = dict(alpha=-1.0, beta=1.0, delta=0.1, sigma=1.0)
# hardening spring, same kind of force: nonlinear but not chaotic
HARDENING = dict(alpha=1.0, beta=1.0, delta=0.2, sigma=0.5)
# double well driven gently, staying mostly in one well: not chaotic
GENTLE = dict(alpha=-1.0, beta=1.0, delta=0.25, sigma=0.3)


@pytest.fixture(scope='module')
def chaotic():
    return simulate_duffing(duration=1500.0, noise=0.02, **CHAOTIC)


@pytest.fixture(scope='module')
def hardening():
    return simulate_duffing(duration=1500.0, noise=0.02, **HARDENING)


def test_true_exponents_have_the_expected_signs(chaotic, hardening):
    assert chaotic.lyap > 0.05
    assert hardening.lyap < -0.05
    assert simulate_duffing(duration=1000.0, **GENTLE).lyap < 0


def test_chaotic_record_reads_chaotic(chaotic):
    ch = analyze_forced_chaos(chaotic.inputd, chaotic.datout, chaotic.fs)
    assert ch.model_ok
    assert ch.verdict == 'chaotic'
    assert ch.jac.lam == pytest.approx(chaotic.lyap, rel=0.25)
    assert ch.twin.lam == pytest.approx(chaotic.lyap, rel=0.5)
    assert ch.decimate > 1                 # 90 samples a period is too fine


def test_hardening_record_reads_not_chaotic(hardening):
    ch = analyze_forced_chaos(hardening.inputd, hardening.datout,
                              hardening.fs)
    assert ch.model_ok
    assert ch.verdict == 'not chaotic'
    assert ch.jac.lam == pytest.approx(hardening.lyap, rel=0.15)
    rows = ch.table(verbose=False)
    assert {r['method'] for r in rows} == {'jacobian', 'twin'}


def test_noise_free_polynomial_model_is_near_exact():
    r = simulate_duffing(duration=600.0, **HARDENING)
    m = PolyNarx.fit(r.inputd, r.datout, r.fs, lags=3, degree=3)
    assert m.one_step_error(r.inputd, r.datout)[0] < 1e-3
    e = conditional_lyapunov(m, r.inputd, r.datout, r.fs)
    assert e.lam == pytest.approx(r.lyap, rel=0.1)


def test_neural_network_model_interface():
    """cva_nn.NarxModel plugs in; with hidden=0 it is a linear model,
    whose exponent is -delta/2 for a linear oscillator."""
    from cva_nn import NarxModel
    from cva_record import decimate_safe
    r = simulate_duffing(duration=1000.0, alpha=1.0, beta=0.0, delta=0.2,
                         sigma=0.5, noise=0.01)
    u, y = decimate_safe(r.inputd, 4), decimate_safe(r.datout, 4)
    m = NarxModel.fit(u, y, r.fs / 4, lags=4, hidden=0)
    ch = analyze_forced_chaos(u, y, r.fs / 4, model=m)
    assert ch.decimate == 1
    assert ch.jac.lam == pytest.approx(-0.1, rel=0.05)
    assert ch.verdict == 'not chaotic'


def test_from_measured_acceleration(chaotic):
    d = integrate(chaotic.accel, chaotic.fs)
    ch = analyze_forced_chaos(chaotic.inputd, d, chaotic.fs, twin=False)
    assert ch.verdict == 'chaotic'


def _runs(kw, k=3, **extra):
    return [simulate_duffing(duration=600.0, noise=0.01, skip=0.0,
                             x0=(0.1 + 1e-4 * i, 0.0), noise_seed=10 + i,
                             **kw, **extra) for i in range(k)]


def test_replicas_tell_chaotic_from_not():
    rc = _runs(CHAOTIC)
    rh = _runs(HARDENING)
    a = replica_consistency([r.datout for r in rc], rc[0].fs,
                            inputs=[r.inputd for r in rc])
    b = replica_consistency([r.datout for r in rh], rh[0].fs,
                            inputs=[r.inputd for r in rh])
    assert a.verdict == 'inconsistent' and a.consistency < 0.6
    assert b.verdict == 'consistent' and b.consistency > 0.99
    # the difference between chaotic runs rises from the noise floor
    assert a.log_diff[-10:].mean() - a.log_diff[:5].mean() > np.log(20)


def test_replicas_with_different_drives_are_inconclusive():
    rs = [simulate_duffing(duration=300.0, seed=s, **HARDENING)
          for s in (0, 1)]
    rp = replica_consistency([r.datout for r in rs], rs[0].fs,
                             inputs=[r.inputd for r in rs])
    assert rp.verdict == 'drive not repeated'


def test_page_with_replicas():
    rc = _runs(CHAOTIC, k=2)
    ch = analyze_forced_chaos(rc[0].inputd, rc[0].datout, rc[0].fs,
                              replicas=[r.datout for r in rc],
                              replica_inputs=[r.inputd for r in rc])
    assert ch.replica.verdict == 'inconsistent'
    assert ch.verdict in ('chaotic', 'conflicting')
    assert plot_chaos(ch) is not None
