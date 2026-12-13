"""
cva_chaos.py
============
Is a randomly excited system chaotic? With the excitation measured.

A structure driven by a random force never settles on a clean attractor,
so the usual tests for chaos (correlation dimension, the 0-1 test, a
Lyapunov exponent from the response alone) read every such record as
noisy, chaotic or not. The question that still has an answer is this:

    driven by the same force, do two slightly different starting states
    stay together or drift apart?

The rate at which they part is the conditional Lyapunov exponent, lambda.

  lambda < 0   the response is fixed by the force; the starting state is
               forgotten (at about the rate -lambda). This holds for any
               stable structure, however nonlinear: a hardening spring, a
               dead zone, a joint softer in tension. A repeated test with
               the same drive gives the same response.
  lambda > 0   the response depends on the force *and* on the state it
               started from, and the difference grows as exp(lambda t).
               This is chaos under random forcing. A double-well (snap-
               through) oscillator driven hard enough to cross between its
               wells does it; driven gently it does not.

Two ways to measure it:

  From one record (conditional_lyapunov). A model of the system is
  identified from the measured input and response: a polynomial NARX
  model (PolyNarx, here, numpy only) or the neural network model of
  cva_nn (NarxModel). Then
    'jacobian'  the model is linearised at each measured state and a small
                difference in the state is carried along the record by
                those slopes. The states visited are the measured ones;
                only the slopes come from the model. The default.
    'twin'      two copies of the model are driven by the measured force
                from starting states a tiny distance apart, and their
                distance is reset every few samples (Benettin's method).
                This depends on the model's own free run staying on the
                behaviour of the record, which the model check reports.
  The record is cut into segments, each giving an estimate, so the result
  carries a standard error. The answer is only as good as the model:
  check that it predicts one step ahead closely and that its free run has
  the size of the measured response (ForcedChaosResult.model_ok).

  From repeated runs (replica_consistency). If the test can be run more
  than once with the same drive signal, compare the responses directly.
  No model is needed. Consistent responses (consistency near that of the
  measured inputs) rule chaos out. Responses that part company although
  the inputs agree show sensitivity to the starting state.

    from cva_chaos import analyze_forced_chaos, plot_chaos
    ch = analyze_forced_chaos(inputd, datout, fs, label='0 dB')
    ch.table()
    plot_chaos(ch)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations, combinations_with_replacement
from typing import List, Optional, Sequence

import numpy as np
from scipy.signal import welch

from cva_nn import _inputs, regressors
from cva_plotting import show_if_enabled


# ---------------------------------------------------------------------------
# a polynomial input-output model
# ---------------------------------------------------------------------------
@dataclass
class PolyNarx:
    """Polynomial NARX model, fitted by least squares:

        y(t) = poly(y(t-1), ..., y(t-lags)) + linear in u(t), ..., u(t-lags)

    with every product of the past responses up to `degree`, and, with
    input_degree = 2, every product of a past response and an input value.
    A cubic in two or three lags is a Duffing oscillator sampled finely.

    It has the interface of cva_nn.NarxModel that this module uses (taps,
    reach, n_out, n_in, predict on cva_nn.regressors rows), so either can
    be handed to conditional_lyapunov.

    The number of terms grows fast with lags * channels: with degree 3,
    3 lags of 1 channel is 20 terms, 3 lags of 4 channels is 455. For many
    channels use degree 2, or NarxModel."""
    fs: float
    lags: int
    degree: int
    input_degree: int
    n_out: int
    n_in: int
    x_mean: np.ndarray
    x_std: np.ndarray
    y_std: np.ndarray
    coef: np.ndarray              # (n_terms, n_out)
    terms: list                   # index tuples into the scaled y regressors
    delays: tuple = None

    @property
    def taps(self):
        return tuple(range(1, self.lags + 1))

    @property
    def reach(self):
        return self.lags

    @staticmethod
    def _terms(n_y: int, degree: int):
        return [c for d in range(1, degree + 1)
                for c in combinations_with_replacement(range(n_y), d)]

    def _features(self, Xs):
        n_y = self.n_out * self.lags
        Z, W = Xs[:, :n_y], Xs[:, n_y:]
        cols = [np.ones(len(Xs))]
        for t in self.terms:
            c = Z[:, t[0]].copy()
            for k in t[1:]:
                c *= Z[:, k]
            cols.append(c)
        F = np.column_stack(cols)
        if W.shape[1]:
            F = np.hstack([F, W])
            if self.input_degree >= 2:
                F = np.hstack([F, (Z[:, :, None] * W[:, None, :])
                               .reshape(len(Xs), -1)])
        return F

    @classmethod
    def fit(cls, u, y, fs: float, lags: int = 3, degree: int = 3,
            input_degree: int = 1, ridge: float = 1e-9):
        """u: (N,) or (N, n_in) measured input (None for none);
        y: (N,) or (N, n_out) measured responses."""
        y = np.asarray(y, float)
        if y.ndim == 1:
            y = y[:, None]
        X, Y, _ = regressors(u, y, lags)
        xm, xs = X.mean(0), X.std(0) + 1e-300
        ys = Y.std(0) + 1e-300
        n_out, n_in = y.shape[1], _inputs(u, len(y)).shape[1]
        m = cls(fs=fs, lags=lags, degree=degree, input_degree=input_degree,
                n_out=n_out, n_in=n_in, x_mean=xm, x_std=xs, y_std=ys,
                coef=None, terms=cls._terms(n_out * lags, degree))
        F = m._features((X - xm) / xs)
        G = F.T @ F
        G[np.diag_indices_from(G)] += ridge * np.trace(G) / len(G)
        m.coef = np.linalg.solve(G, F.T @ (Y / ys))
        return m

    def predict(self, X):
        Xs = (np.asarray(X, float) - self.x_mean) / self.x_std
        return (self._features(Xs) @ self.coef) * self.y_std

    def one_step_error(self, u, y):
        y = np.asarray(y, float).reshape(len(y), -1)
        X, Y, _ = regressors(u, y, self.lags)
        return np.sqrt(np.mean((self.predict(X) - Y) ** 2, axis=0)) / Y.std(0)


# ---------------------------------------------------------------------------
# stepping any model of the cva_nn layout
# ---------------------------------------------------------------------------
def _rows(model, hist, u2, t):
    """Regressor rows for target sample t from histories hist
    (B, reach, n_out), hist[:, k] = y(t-1-k), and the measured input."""
    B = hist.shape[0]
    D = model.taps
    ut = [np.broadcast_to(u2[t], (B, u2.shape[1]))]
    ud = [np.broadcast_to(u2[t - d], (B, u2.shape[1])) for d in D]
    return np.hstack([hist[:, d - 1] for d in D] + ut + ud)


def _free_run(model, u2, hist, t0, steps):
    """Run B copies of the model from histories hist at sample t0 for
    `steps` samples on its own predictions. Returns (B, steps, n_out)."""
    hist = hist.copy()
    out = np.empty((hist.shape[0], steps, model.n_out))
    for s in range(steps):
        p = model.predict(_rows(model, hist, u2, t0 + s))
        out[:, s] = p
        hist = np.concatenate([p[:, None], hist[:, :-1]], axis=1)
    return out


def _history(y, t0, M):
    """Measured history before sample t0: (reach, n_out), newest first."""
    return y[t0 - 1 - np.arange(M)]


def mean_period(y, fs):
    """Mean period of the response in seconds, from the spectral centroid
    of the summed spectral densities."""
    y = np.asarray(y, float).reshape(len(y), -1)
    f, p = welch(y - y.mean(0), fs=fs, nperseg=min(len(y), 4096), axis=0)
    p = (p / (p.sum(0) + 1e-300)).sum(1)
    fc = float((f * p).sum() / p.sum())
    return 1.0 / fc if fc > 0 else np.nan


def auto_decimation(u, y, fs, samples_per_period: float = 20.0,
                    share: float = 0.995, margin: float = 1.6) -> int:
    """Decimation factor leaving about `samples_per_period` samples per
    mean period of the response, but keeping the new Nyquist frequency
    (as passed by the decimation filter, 0.8 of it) at least `margin`
    times the frequency below which `share` of the input and response
    power lies."""
    y = np.asarray(y, float).reshape(len(y), -1)
    q_per = mean_period(y, fs) * fs / samples_per_period
    sig = np.hstack([y, _inputs(u, len(y))])
    f, p = welch(sig - sig.mean(0), fs=fs, nperseg=min(len(y), 4096), axis=0)
    c = np.cumsum(p, 0) / (p.sum(0) + 1e-300)
    f_top = max(f[min(np.searchsorted(c[:, k], share), len(f) - 1)]
                for k in range(sig.shape[1]))
    q_band = 0.8 * fs / (2 * margin * f_top) if f_top > 0 else q_per
    q = int(np.floor(min(q_per, q_band)))
    return max(q, 1)


def integrate(a, fs: float, times: int = 2, f_low: float = None):
    """Integrate a measured signal `times` times (2: acceleration to
    displacement) in the frequency domain, with a high-pass below f_low Hz
    (order-8 Butterworth shape) to stop the drift. f_low defaults to a
    quarter of the mean frequency of the signal after integration.

    The polynomial model is built in terms of displacement, where the
    restoring force is a polynomial; fitted to accelerations directly it
    fails the model check. On the Duffing records f_low between a tenth
    and a quarter of the mean frequency gave the right lambda; much lower
    lets the drift in, and the model fails the check."""
    a = np.asarray(a, float)
    shape = a.shape
    a = a.reshape(len(a), -1)
    a = a - a.mean(0)
    N = len(a)
    A = np.fft.rfft(a, axis=0)
    f = np.fft.rfftfreq(N, 1.0 / fs)
    g = np.zeros(len(f), complex)
    m = f > 0
    g[m] = (1.0 / (2j * np.pi * f[m])) ** times

    def run(f_cut):
        h = g.copy()
        h[m] *= 1.0 / np.sqrt(1.0 + (f_cut / f[m]) ** 16)
        return np.fft.irfft(A * h[:, None], n=N, axis=0)

    if f_low is None:
        # the mean frequency of the integrated signal, taken with a cut
        # well below the band, then a quarter of it
        f_low = 0.25 / mean_period(run(1.0 / (N / fs) * 20), fs)
    return run(f_low).reshape(shape)


# ---------------------------------------------------------------------------
# conditional Lyapunov exponent
# ---------------------------------------------------------------------------
@dataclass
class LyapEstimate:
    method:   str
    lam:      float               # 1/s, mean over segments
    se:       float               # standard error of lam
    segments: np.ndarray          # 1/s, one per segment
    t_run:    np.ndarray          # s, time along the record
    running:  np.ndarray          # 1/s, cumulative estimate at t_run
    diverged: bool = False        # twin: the model's free run blew up


def _jacobian_chunk(model, X, n_y, y_std, rel=1e-5):
    """d prediction / d past responses: (n, n_out, n_y) by central
    differences. Steps are `rel` of each channel's rms."""
    n = len(X)
    J = np.empty((n, model.n_out, n_y))
    for j in range(n_y):
        h = rel * y_std[j % model.n_out]
        Xp, Xm = X.copy(), X.copy()
        Xp[:, j] += h
        Xm[:, j] -= h
        J[:, :, j] = (model.predict(Xp) - model.predict(Xm)) / (2 * h)
    return J


def _segment_stats(logs, fs, segments, settle):
    """Per-segment and running exponents from per-sample log growth."""
    logs = logs[settle:]
    n = len(logs)
    edges = np.linspace(0, n, segments + 1).astype(int)
    seg = np.array([logs[a:b].sum() / ((b - a) / fs)
                    for a, b in zip(edges[:-1], edges[1:]) if b > a])
    cum = np.cumsum(logs)
    k = np.arange(1, n + 1)
    lam = float(seg.mean())
    se = float(seg.std(ddof=1) / np.sqrt(len(seg))) if len(seg) > 1 else np.nan
    return lam, se, seg, (settle + k) / fs, cum / (k / fs)


def conditional_lyapunov(model, u, y, fs: float, method: str = 'jacobian',
                         segments: int = 8, settle: float = 0.05,
                         renorm: int = 10, d0: float = 1e-7,
                         chunk: int = 4096, seed: int = 0) -> LyapEstimate:
    """
    Largest conditional Lyapunov exponent of `model` driven by the measured
    input u, in 1/s.

    model   : PolyNarx, cva_nn.NarxModel, or anything with taps, reach,
              n_out, predict(rows) on cva_nn.regressors rows.
    method  : 'jacobian' (slopes of the model at the measured states) or
              'twin' (two free runs of the model, Benettin's method).
    segments: the record is cut into this many pieces after the first
              `settle` fraction, which lets the difference vector line up
              with its most unstable direction. The spread of the pieces
              gives the standard error.
    renorm  : twin only, samples between resets of the distance (d0, as a
              fraction of the response rms).
    """
    y = np.asarray(y, float)
    y = y.reshape(len(y), -1)
    u2 = _inputs(u, len(y))
    M, D, n_out = model.reach, model.taps, model.n_out
    ys = y.std(0) + 1e-300
    N = len(y)
    rng = np.random.default_rng(seed)
    v = rng.standard_normal((M, n_out)) * ys
    v /= np.linalg.norm(v / ys)

    if method == 'jacobian':
        X, _, tgt = regressors(u2 if u2.shape[1] else None, y, 0, D)
        n_y = len(D) * n_out
        logs = np.zeros(len(tgt))
        ring = v.copy()                  # ring[k] = dy(t-1-k)
        i = 0
        for a in range(0, len(tgt), chunk):
            J = _jacobian_chunk(model, X[a:a + chunk], n_y, ys)
            for Jt in J:
                past = np.concatenate([ring[d - 1] for d in D])
                new = Jt @ past
                ring = np.concatenate([new[None], ring[:-1]])
                nrm = np.linalg.norm(ring / ys)
                if not np.isfinite(nrm) or nrm == 0:
                    nrm = 1.0
                logs[i] = np.log(nrm)
                ring /= nrm
                i += 1
        lam, se, seg, tr, run = _segment_stats(
            logs, fs, segments, int(settle * len(logs)))
        return LyapEstimate('jacobian', lam, se, seg, tr, run)

    if method != 'twin':
        raise ValueError("method must be 'jacobian' or 'twin'")
    t0 = M
    main = _history(y, t0, M)
    pert = main + d0 * v
    n_steps = (N - t0) // renorm
    logs = np.zeros(n_steps * renorm)
    diverged = False
    big = 1e3 * ys
    for s in range(n_steps):
        ta = t0 + s * renorm
        run = _free_run(model, u2, np.stack([main, pert]), ta, renorm)
        main = np.concatenate([run[0, ::-1], main])[:M]
        pert = np.concatenate([run[1, ::-1], pert])[:M]
        if np.any(~np.isfinite(main)) or np.any(np.abs(main) > big):
            diverged = True
            logs = logs[:s * renorm]
            break
        d = np.linalg.norm((pert - main) / ys)
        d = d if d > 0 else d0
        logs[s * renorm:(s + 1) * renorm] = np.log(d / d0) / renorm
        pert = main + (pert - main) * (d0 / d)
    if len(logs) < 10 * renorm:
        return LyapEstimate('twin', np.nan, np.nan, np.array([]),
                            np.array([]), np.array([]), diverged=True)
    lam, se, seg, tr, run = _segment_stats(
        logs, fs, segments, int(settle * len(logs)))
    return LyapEstimate('twin', lam, se, seg, tr, run, diverged)


# ---------------------------------------------------------------------------
# repeated runs with the same drive
# ---------------------------------------------------------------------------
def _consistency(a, b):
    """1 for identical signals, about 0 for unrelated ones of equal size."""
    a = a - a.mean(0)
    b = b - b.mean(0)
    return float(1.0 - np.mean((a - b) ** 2)
                 / (np.mean(a ** 2) + np.mean(b ** 2) + 1e-300))


@dataclass
class ReplicaResult:
    n_runs:       int
    consistency:  float           # responses, mean over pairs of runs
    input_consistency: float      # inputs, nan if not given
    t_win:        np.ndarray      # s, window centres
    cons_t:       np.ndarray      # responses' consistency in each window
    t_diff:       np.ndarray      # s, centres of one-period windows
    log_diff:     np.ndarray      # log (rms difference / rms response) there
    verdict:      str


def replica_consistency(runs: Sequence, fs: float, inputs: Sequence = None,
                        window: float = None, skip: float = 0.0
                        ) -> ReplicaResult:
    """
    Compare responses to the same drive signal, played more than once.

    runs   : list of (N,) or (N, n_out) responses, one per run, sample-
             aligned (the same sample of the drive at the same row).
    inputs : the measured inputs of the same runs, if kept. Their
             consistency is the most the responses can reach: controller
             repeatability and measurement noise limit both.
    window : seconds per window for the consistency against time (default
             a twentieth of the record).
    skip   : seconds dropped from the start (the controller's ramp-up).

    The verdict:
      consistent       responses agree nearly as well as the inputs:
                       the response is fixed by the drive; not chaotic.
      inconsistent     inputs agree but responses do not: sensitive to the
                       starting state (chaos), or something else in the
                       test is not repeated.
      partly           in between.
      drive not repeated  the inputs themselves disagree; no conclusion.

    log_diff shows how the difference between runs develops: where they
    start from nearly the same state it sits at the measurement noise and
    then, if the system is chaotic, rises to the size of the response. Its
    slope is too rough to estimate lambda from, since the noise hides the
    start of the rise.
    """
    R = len(runs)
    if R < 2:
        raise ValueError('at least two runs are needed')
    n = min(len(r) for r in runs)
    k0 = int(round(skip * fs))
    Y = [np.asarray(r, float).reshape(len(r), -1)[k0:n] for r in runs]
    n -= k0
    pairs = list(combinations(range(R), 2))
    cons = float(np.mean([_consistency(Y[i], Y[j]) for i, j in pairs]))
    if inputs is not None:
        U = [np.asarray(r, float).reshape(len(r), -1)[k0:k0 + n]
             for r in inputs]
        cons_u = float(np.mean([_consistency(U[i], U[j]) for i, j in pairs]))
    else:
        cons_u = np.nan

    w = int(round((window or n / fs / 20) * fs))
    w = max(min(w, n // 4), 4)
    starts = np.arange(0, n - w + 1, w)
    cons_t = np.array([np.mean([_consistency(Y[i][s:s + w], Y[j][s:s + w])
                                for i, j in pairs]) for s in starts])
    scale = np.sqrt(np.mean([np.mean((y - y.mean(0)) ** 2) for y in Y]))
    t_win = (starts + w / 2) / fs

    # the difference against time, in windows of one mean period
    wg = max(int(round(mean_period(Y[0], fs) * fs)), 2)
    sg = np.arange(0, n - wg + 1, wg)
    diff = np.array([np.sqrt(np.mean([np.mean((Y[i][s:s + wg]
                                               - Y[j][s:s + wg]) ** 2)
                                      for i, j in pairs])) for s in sg])
    log_diff = np.log(diff / scale + 1e-300)
    t_diff = (sg + wg / 2) / fs

    ref = cons_u if np.isfinite(cons_u) else 1.0
    if np.isfinite(cons_u) and cons_u < 0.8:
        verdict = 'drive not repeated'
    elif cons >= 0.8 * ref:
        verdict = 'consistent'
    elif cons < 0.5 * ref:
        verdict = 'inconsistent'
    else:
        verdict = 'partly'
    return ReplicaResult(R, cons, cons_u, t_win, cons_t, t_diff, log_diff,
                         verdict)


# ---------------------------------------------------------------------------
# the whole check on one record
# ---------------------------------------------------------------------------
@dataclass
class ForcedChaosResult:
    label:      str
    fs:         float
    names:      List[str]
    period:     float             # s, mean period of the response
    model:      object
    one_step:   np.ndarray        # one-step error / rms, per channel
    free_ratio: np.ndarray        # rms of the model's free run / measured
    free_err:   np.ndarray        # free-run error / rms after `horizons`
    horizons:   np.ndarray        # s
    jac:        LyapEstimate
    twin:       Optional[LyapEstimate]
    replica:    Optional[ReplicaResult]
    decimate:   int = 1           # the record was decimated by this first
    free_t:     np.ndarray = field(repr=False, default=None)
    free_y:     np.ndarray = field(repr=False, default=None)
    meas_y:     np.ndarray = field(repr=False, default=None)

    @property
    def model_ok(self) -> bool:
        """The model predicts one step ahead to 5% and its free run has the
        size of the response to within 30%."""
        return bool(np.all(self.one_step < 0.05)
                    and np.all(np.abs(np.log(self.free_ratio)) < np.log(1.3)))

    def _read(self, e: LyapEstimate):
        if e is None or not np.isfinite(e.lam):
            return 'no estimate'
        # an exponent below 2% per mean period, or within two standard
        # errors of zero, cannot be told from zero
        tiny = 0.02 / self.period
        if e.lam - 2 * e.se > 0 and e.lam > tiny:
            return 'chaotic'
        if e.lam + 2 * e.se < 0 and e.lam < -tiny:
            return 'not chaotic'
        return 'borderline'

    @property
    def verdict(self) -> str:
        """'chaotic', 'not chaotic', 'borderline', or 'conflicting'.

        Taken from the jacobian estimate, which follows the measured
        states. Replicas, where given, are a model-free check and win when
        they are conclusive and the two disagree ('conflicting' is then
        reported so that the disagreement is seen)."""
        v = self._read(self.jac)
        if self.replica is not None:
            r = {'consistent': 'not chaotic',
                 'inconsistent': 'chaotic'}.get(self.replica.verdict)
            if r is not None and v in ('chaotic', 'not chaotic') and r != v:
                return 'conflicting'
            if r is not None and v not in ('chaotic', 'not chaotic'):
                return r
        return v

    def table(self, verbose: bool = True):
        rows = []
        for e in (self.jac, self.twin):
            if e is not None:
                rows.append(dict(method=e.method, lam=e.lam, se=e.se,
                                 per_period=e.lam * self.period,
                                 reads=self._read(e), diverged=e.diverged))
        if verbose:
            dec = (f", decimated by {self.decimate} to {self.fs:.4g} Hz"
                   if self.decimate > 1 else '')
            print(f"\n{self.label}: conditional Lyapunov exponent "
                  f"(mean period {self.period:.4g} s{dec})")
            print(f"  model: one-step error "
                  + ', '.join(f"{v:.2%}" for v in self.one_step)
                  + "; free-run rms / measured "
                  + ', '.join(f"{v:.2f}" for v in self.free_ratio)
                  + ('' if self.model_ok else '   <- model check failed'))
            print(f"{'method':>10} {'lambda 1/s':>11} {'+/- s.e.':>9} "
                  f"{'per period':>10}  reads as")
            for r in rows:
                note = '  (model free run blew up)' if r['diverged'] else ''
                print(f"{r['method']:>10} {r['lam']:11.4g} {r['se']:9.2g} "
                      f"{r['per_period']:10.3f}  {r['reads']}{note}")
            if self.replica is not None:
                rp = self.replica
                print(f"  replicas: {rp.n_runs} runs, response consistency "
                      f"{rp.consistency:.3f}, input "
                      f"{rp.input_consistency:.3f}: {rp.verdict}")
            print(f"  verdict: {self.verdict}")
        return rows


def analyze_forced_chaos(inputd, datout, fs: float, label: str = '',
                         names: Sequence[str] = None, channels=None,
                         model=None, lags: int = 4, degree: int = 3,
                         input_degree: int = 1, twin: bool = True,
                         segments: int = 8, replicas: Sequence = None,
                         replica_inputs: Sequence = None,
                         replica_skip: float = 0.0, decimate: int = None,
                         samples_per_period: float = 20.0
                         ) -> ForcedChaosResult:
    """
    The conditional Lyapunov exponent of one record with a measured input,
    and, if repeated runs are given, their consistency.

    inputd   : (N,) or (N, n_in) measured excitation.
    datout   : (N,) or (N, n_out) measured responses.
    channels : responses to use (default all). Each is a state variable of
               the model, so a few well-chosen ones are better than many.
    model    : an already fitted model (PolyNarx or cva_nn.NarxModel). If
               None a PolyNarx(lags, degree, input_degree) is fitted. A
               model given here must have been fitted at the rate the
               record is analysed at (pass decimate=1 to keep fs).
    decimate : the record is decimated by this factor before the model is
               fitted (cva_record.decimate_safe, both input and response).
               None chooses it: about `samples_per_period` samples per
               mean period, keeping the new Nyquist frequency at least
               1.6 times above the band that holds 99.5% of the input and
               response power. Measurement noise matters most when the
               record is finely sampled: the step from one sample to the
               next is then small beside the noise, and a model fitted to
               it is biased towards too much damping. On the Duffing
               records with 2% noise, 90 samples per period read lambda
               3 to 10 times too negative; 20 read it within 10%.
    replicas, replica_inputs : responses (and inputs) of repeated runs with
               the same drive, for replica_consistency. The record itself
               may be one of them.
    """
    y = np.asarray(datout, float)
    y = y.reshape(len(y), -1)
    if channels is not None:
        y = y[:, list(channels)]
    names = (list(names) if names is not None
             else [f"ch {c + 1}" for c in range(y.shape[1])])
    if channels is not None and len(names) != y.shape[1]:
        names = [names[c] for c in channels]
    u2 = _inputs(inputd, len(y))
    fs_record = fs
    if decimate is None:
        decimate = (1 if model is not None
                    else auto_decimation(u2, y, fs, samples_per_period))
    if decimate > 1:
        from cva_record import decimate_safe
        y = decimate_safe(y, decimate)
        u2 = decimate_safe(u2, decimate) if u2.shape[1] else u2[:len(y)]
        fs = fs / decimate
    if model is None:
        model = PolyNarx.fit(u2, y, fs, lags=lags, degree=degree,
                             input_degree=input_degree)
    period = mean_period(y, fs)

    # model check: one step, and free runs from many starts
    X, Y, _ = regressors(u2, y, 0, model.taps)
    one = np.sqrt(np.mean((model.predict(X) - Y) ** 2, 0)) / Y.std(0)
    M = model.reach
    H = max(int(round(period * fs)), 2)
    horizons = np.unique(np.clip(np.round(np.array([0.1, 0.25, 0.5, 1, 2])
                                          * H).astype(int), 1, None))
    starts = np.linspace(M, len(y) - horizons[-1] - 1, 200).astype(int)
    hist = np.stack([_history(y, t, M) for t in starts])
    P = np.empty((len(starts), horizons[-1], y.shape[1]))
    with np.errstate(all='ignore'):
        # one batch per start sample would be slow; run them side by side
        # by stepping each start's own input
        for k, t in enumerate(starts):
            P[k] = _free_run(model, u2, hist[k:k + 1], t, horizons[-1])[0]
        free_err = np.array([float(np.sqrt(np.nanmean(
            ((P[:, h - 1] - y[starts + h - 1]) / y.std(0)) ** 2)))
            for h in horizons])
        long = min(len(y) - M, int(50 * period * fs) + 1)
        fr = _free_run(model, u2, _history(y, M, M)[None], M, long)[0]
        ratio = (np.nanstd(fr, 0) / y.std(0) if np.all(np.isfinite(fr))
                 else np.full(y.shape[1], np.inf))
    show = min(long, int(10 * period * fs) + 1)

    jac = conditional_lyapunov(model, u2, y, fs, 'jacobian', segments)
    tw = (conditional_lyapunov(model, u2, y, fs, 'twin', segments)
          if twin else None)
    rep = None
    if replicas is not None:
        rep = replica_consistency(
            [np.asarray(r, float).reshape(len(r), -1)[:, list(channels)]
             if channels is not None else r for r in replicas],
            fs_record, replica_inputs, skip=replica_skip)
    return ForcedChaosResult(
        label=label, fs=fs, names=names, period=period, model=model,
        decimate=int(decimate),
        one_step=one, free_ratio=ratio, free_err=free_err,
        horizons=horizons / fs, jac=jac, twin=tw, replica=rep,
        free_t=(M + np.arange(show)) / fs, free_y=fr[:show],
        meas_y=y[M:M + show])


# ---------------------------------------------------------------------------
# page
# ---------------------------------------------------------------------------
def plot_chaos(ch: ForcedChaosResult, channel: int = 0, save_path=None,
               dpi: int = 130):
    """Four panels: the exponent from each segment; its running estimate
    along the record; the model's free run against the measured response;
    and either the replicas' consistency against time or the model's
    prediction error against horizon."""
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    colors = {'jacobian': 'tab:blue', 'twin': 'tab:orange'}
    ests = [e for e in (ch.jac, ch.twin) if e is not None and len(e.segments)]

    ax = axes[0, 0]
    for j, e in enumerate(ests):
        x = np.arange(len(e.segments)) + 1 + (j - 0.5 * (len(ests) - 1)) * 0.15
        ax.plot(x, e.segments, 'o', color=colors[e.method],
                label=f"{e.method}: {e.lam:.3g} ± {2 * e.se:.2g} 1/s")
        ax.axhspan(e.lam - 2 * e.se, e.lam + 2 * e.se,
                   color=colors[e.method], alpha=0.15)
    ax.axhline(0, color='k', lw=0.8)
    ax.set_xlabel('segment of the record')
    ax.set_ylabel('λ, 1/s')
    ax.set_title('1. Conditional Lyapunov exponent, per segment '
                 '(band: ±2 s.e.)', fontsize=10, loc='left')
    ax.legend(fontsize=8)

    ax = axes[0, 1]
    for e in ests:
        ax.plot(e.t_run, e.running, color=colors[e.method], label=e.method)
    ax.axhline(0, color='k', lw=0.8)
    ax.set_xlabel('time, s')
    ax.set_ylabel('λ, 1/s')
    lo = min([np.percentile(e.running, 2) for e in ests] + [0])
    hi = max([np.percentile(e.running, 98) for e in ests] + [0])
    ax.set_ylim(lo - 0.1 * (hi - lo + 1e-12), hi + 0.1 * (hi - lo + 1e-12))
    ax.set_title('2. Running estimate along the record', fontsize=10,
                 loc='left')
    ax.legend(fontsize=8)

    ax = axes[1, 0]
    c = min(channel, ch.meas_y.shape[1] - 1)
    ax.plot(ch.free_t, ch.meas_y[:, c], color='k', lw=1, label='measured')
    ax.plot(ch.free_t, ch.free_y[:, c], color='tab:red', lw=1,
            label='model, free run on the measured input')
    ax.set_xlabel('time, s')
    ax.set_ylabel(ch.names[c])
    ax.set_title(f"3. Model check: one-step error {ch.one_step[c]:.2%}, "
                 f"free-run rms ratio {ch.free_ratio[c]:.2f}"
                 + ('' if ch.model_ok else '  (check failed)'),
                 fontsize=10, loc='left')
    ax.legend(fontsize=8, loc='upper right')

    ax = axes[1, 1]
    if ch.replica is not None:
        rp = ch.replica
        ax.semilogy(rp.t_diff, np.exp(rp.log_diff), color='tab:green',
                    label=f"consistency of responses {rp.consistency:.3f}"
                    + (f", of inputs {rp.input_consistency:.3f}"
                       if np.isfinite(rp.input_consistency) else ''))
        ax.set_xlabel('time, s')
        ax.set_ylabel('rms difference between runs / rms')
        ax.set_title(f"4. Repeated runs with the same drive ({rp.n_runs}): "
                     f"{rp.verdict}", fontsize=10, loc='left')
    else:
        ax.plot(ch.horizons / ch.period, ch.free_err, 'o-', color='tab:red')
        ax.axhline(1.0, color='0.4', ls='--', label='no better than zero')
        ax.set_xlabel('horizon, mean periods')
        ax.set_ylabel('free-run error / rms')
        ax.set_title('4. Model prediction error against horizon',
                     fontsize=10, loc='left')
    ax.legend(fontsize=8)
    for a in axes.flat:
        a.grid(True, alpha=0.3)

    fig.suptitle(f"{ch.label}: chaos under the measured excitation "
                 f"(reads as: {ch.verdict})", fontsize=13)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.text(0.5, 0.005,
             "λ < 0: the response is fixed by the input and the starting "
             "state is forgotten.   λ > 0: nearby starting states part as "
             "exp(λ t) under the same input (chaos).",
             ha='center', va='bottom', fontsize=9, color='0.25')
    if save_path:
        fig.savefig(save_path, dpi=dpi)
    show_if_enabled()
    return fig
