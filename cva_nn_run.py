"""
cva_nn_run.py
=============
A neural network fit presented as a CVARun, so that every plot and every
later stage written for the sweep (clustering, mode tracking, modal levels,
conditions, mode shapes, reconstruction) works on the network unchanged.

The sweep fits one linear model per window. The network is one model for the
whole record; its slopes with respect to the past responses, averaged over a
window, are a local linear model there (see cva_nn). Put in companion form,

    x(t) = [y(t), y(t-1), ..., y(t-L+1)],     x(t+1) = Phi x(t) + (input terms)

that local model has the same parts a sweep window has: a transition matrix
Phi, a map from the stored history to the state, and the states of the
samples around it. NetworkRun fills CVARun.windows with those.

Differences from a sweep run, which the plots inherit:

- The order is fixed at n_out * lags in every window. A network has no
  order to choose, so the model-order indicator (and the part of the
  conditions test that uses it) says nothing here.
- The state is the measured response history itself, so "fitted" response
  is exact by construction. What the network adds is Phi: which modes the
  history is split into, and how they change along the record.
- "Iterated pred." is the network's own free run, not the sweep's
  window-by-window projection.

The fit runs in a separate process (fit_in_subprocess). PyTorch and the
sweep's worker threads do not share a process well, and the GUI then never
loads PyTorch at all.

Command line (what the subprocess runs):
    python cva_nn_run.py job.npz result.npz
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from dataclasses import replace
from pathlib import Path

import numpy as np

from cva_run import CVAConfig, CVARun, CVAWindowResult

DEFAULTS = dict(lags=8, steps=10, epochs=120, tune_epochs=30, hidden=128,
                layers=3, fit_fraction=2 / 3, stride=250, average=960,
                horizons=(1, 2, 5, 10, 25, 50, 100, 250), trace_len=100,
                n_traces=40, seed=0, transient=False, response_only=False,
                whole_max=20000, far_lags=(), slow_decimate=0, slow_lags=16,
                slow_lead=None, reading='secant', scale_free=0.0,
                level_input=True)

# a pair of models: the second is fitted to a decimated copy of the record
SLOW = 'slow__'                 # prefix of the second model's result arrays
PAIR_TRIM = 20                  # decimated samples dropped at each end


# =============================================================================
# the fit (needs PyTorch; run in the subprocess)
# =============================================================================

def fit_and_linearise(u, y, fs, verbose=True, **settings):
    """Fit the network to the first part of the record, tune it over a short
    run, and linearise it at the sweep's window positions.

    transient     : a transient has no second part like the first to test
                    on, so the whole record is fitted. The network is chosen
                    on short stretches held back all along the record, and
                    the test shown is one free run from the first samples to
                    the end. The errors are then errors on fitted data.
    response_only : the model has no input: the next response from the past
                    responses alone. For a free decay after an impact that
                    was not measured; the record must start after the
                    impact. u is then used for nothing.

    far_lags      : samples back, beyond the adjacent `lags`, that the model
                    also sees; (13, 25) with lags=3 gives delays 1, 2, 3,
                    13, 25. For a slow mode beside a fast one: the model
                    reaches a good part of the slow cycle with few
                    coefficients. The local models then cover every sample
                    back to the furthest delay, and 'lags' in the result is
                    that reach.

    scale_free    : 0, or the floor of the scale for a network that works
                    on the shape of the recent history (NarxModel.fit).
                    level_input says whether it is also told the level.

    reading       : how a local model is read from the network over the
                    `average` samples about each window. 'secant' fits a
                    linear model to the network's predictions there; its
                    poles are the frequencies the response oscillates at,
                    as a model fitted to that window would give. 'tangent'
                    averages the network's slopes, which overstates a shift
                    of frequency with amplitude (see
                    NarxModel.secant_slopes). A span too short for the
                    secant fit falls back to the tangent.

    Returns a dict of plain arrays (what NetworkRun.from_result needs)."""
    from cva_nn import NarxModel            # loads scikit-learn, then PyTorch
    s = {**DEFAULTS, **settings}
    L, steps = int(s['lags']), int(s['steps'])
    far = sorted({int(v) for v in s['far_lags'] if int(v) > L})
    delays = tuple(range(1, L + 1)) + tuple(far) if far else None
    n_adj = L
    L = delays[-1] if far else L        # from here on: how far back it sees
    y = np.asarray(y, float)
    transient = bool(s['transient'])
    free = bool(s['response_only'])
    N = len(y)
    # no input columns is a model of the response alone
    u = (np.zeros((N, 0)) if free
         else np.asarray(u, float).reshape(N, -1))
    ntr = N if transient else int(np.clip(round(s['fit_fraction'] * N),
                                          20 * L, N))
    holdout = 'spread' if transient else 'end'
    say = print if verbose else (lambda *a, **k: None)

    say(f'Network fit: {N} samples, {y.shape[1]} responses, '
        + ('no input (responses only)' if free
           else f'{u.shape[1]} input(s)')
        + ('; fitted on the whole record (transient)' if ntr == N
           else f'; fitted on the first {ntr / fs:.1f} s'), flush=True)
    if far:
        say(f'  delays (samples back): {", ".join(map(str, delays))}')
    lin = NarxModel.fit(u[:ntr], y[:ntr], fs, lags=n_adj, hidden=0,
                        delays=delays)
    say('  training on one-step error ...', flush=True)
    net = NarxModel.fit(u[:ntr], y[:ntr], fs, lags=n_adj, delays=delays,
                        hidden=int(s['hidden']),
                        layers=int(s['layers']), epochs=int(s['epochs']),
                        seed=int(s['seed']), verbose=verbose,
                        holdout=holdout, scale_free=float(s['scale_free']),
                        level_input=bool(s['level_input']))

    # the part the models have not seen, or the whole record if all was used
    lo = ntr if N - ntr > 4 * max(s['horizons']) else 0
    ut, yt = u[lo:], y[lo:]
    H = [int(h) for h in s['horizons'] if h < len(yt) // 4]
    res = dict(lags=L, steps=steps, fs=float(fs), n_fit=ntr, test_from=lo,
               horizons=np.array(H), transient=int(transient),
               response_only=int(free),
               delays=np.array(delays if far else range(1, L + 1)))
    res['one_lin'] = lin.one_step_error(ut, yt)
    res['one_one'] = net.one_step_error(ut, yt)
    res['err_lin'] = lin.free_run_error(ut, yt, H)[0]
    res['err_one'] = net.free_run_error(ut, yt, H)[0]
    tuned = (np.nan, np.nan)
    if steps > 1:
        say(f'  tuning over runs of {steps} steps ...', flush=True)
        tuned = net.tune(u[:ntr], y[:ntr], steps, epochs=int(s['tune_epochs']),
                         seed=int(s['seed']), verbose=verbose)
        if tuned[1] >= tuned[0]:
            say('  tuning gained nothing; the one-step network is kept')
    res['tuned'] = np.array(tuned)
    res['one_net'] = net.one_step_error(ut, yt)
    res['err_net'] = net.free_run_error(ut, yt, H)[0]

    # free runs to draw: evenly spaced starts over the test part
    K = int(min(s['trace_len'], len(yt) // 4))
    starts = np.linspace(L, len(yt) - K - 1, int(s['n_traces'])).astype(int)
    res['trace_starts'] = starts + lo
    res['trace_net'] = net.free_run(ut, yt, starts, K)
    res['trace_lin'] = lin.free_run(ut, yt, starts, K)

    if transient:
        # the test a transient allows: one run from the first samples to the
        # end on the model's own predictions
        n_run = int(min(N - L, s['whole_max']))
        say(f'  one free run of {n_run} samples from the start ...',
            flush=True)
        scale = y[L:L + n_run].std(0) + 1e-300
        for key, m in (('whole_net', net), ('whole_lin', lin)):
            w = m.free_run(u, y, [L], n_run)[0]
            res[key] = w
            res[key + '_err'] = float(np.sqrt(np.mean(
                ((w - y[L:L + n_run]) / scale) ** 2)))

    # local models at the sweep's window positions: window kw holds samples
    # kw .. kw+L-1 and its model predicts sample kw+L
    stride, average = int(s['stride']), int(s['average'])
    n_win = N - L
    kws = np.arange(0, n_win, stride)
    kws = kws[kws + L < N]
    say(f'  linearising at {len(kws)} windows, slopes averaged over '
        f'{average} samples ...', flush=True)
    at = np.clip(kws + L, L + 1, N - 1)
    res['kws'] = kws
    res['average'] = average
    res['stride'] = stride
    reading = str(s['reading'])
    if reading not in ('secant', 'tangent'):
        raise ValueError(f"reading must be 'secant' or 'tangent', "
                         f"not {reading!r}")
    n_coef = y.shape[1] * len(net.taps) + u.shape[1] * (len(net.taps) + 1)
    if reading == 'secant' and average < 3 * n_coef:
        say(f'  the span of {average} samples is too short for a secant '
            f'model of {n_coef} coefficients: averaged slopes are used')
        reading = 'tangent'
    res['reading'] = np.array(reading)
    res['slopes'] = net.full_slopes(
        net.secant_slopes(u, y, at, average) if reading == 'secant'
        else net.averaged_slopes(u, y, at, average))
    res['slopes_lin'] = lin.full_slopes(lin.local_slopes(u, y, at[:1])[0])

    say('  free-run error (rms error / rms response):')
    say('    ' + f"{'samples ahead':>22}" + ''.join(f'{h:>9d}' for h in H))
    for name, key in (('single linear model', 'err_lin'),
                      ('network, one step', 'err_one'),
                      (f'tuned over {steps} steps', 'err_net')):
        say('    ' + f'{name:>22}' + ''.join(f'{v:>9.4f}' for v in res[key]))
    if transient:
        say(f"  one free run over the whole record: linear model "
            f"{res['whole_lin_err']:.4f}, network {res['whole_net_err']:.4f}")
    say('Network fit done.', flush=True)
    return res, net


def _factors(q):
    """q as a product of primes, smallest first."""
    out, f = [], 2
    while q > 1:
        while q % f == 0:
            out.append(f)
            q //= f
        f += 1
    return out


def decimated(time, u, y, q, trim=PAIR_TRIM, lead=0):
    """The record at 1/q of its sample rate: low-pass filtered with no
    phase shift, in stages, and every q-th sample kept. The filter is not
    right within a few samples of each end, so `trim` decimated samples are
    dropped there. Returns time, u, y.

    lead : the input is returned this many decimated samples ahead of the
           time and the response beside it (see slow_lead in fit_pair), and
           the record is that much shorter."""
    from scipy.signal import decimate
    q = int(q)
    y = np.asarray(y, float)
    u = np.asarray(u, float).reshape(len(y), -1)

    def dec(x):
        if x.shape[1] == 0:
            return x[::q]
        for f in _factors(q):
            x = decimate(x, f, ftype='fir', axis=0, zero_phase=True)
        return x
    t = np.asarray(time, float)[::q]
    keep = slice(trim, len(t) - trim)
    t, u, y = t[keep], dec(u)[keep], dec(y)[keep]
    lead = int(lead)
    return (t[:-lead], u[lead:], y[:-lead]) if lead > 0 else (t, u, y)


def slow_lead(settings):
    """How far ahead the second model of a pair sees the input, in
    decimated samples: none without an input, else slow_lead, or half the
    second model's lags if that is not given."""
    s = {**DEFAULTS, **settings}
    if s['response_only']:
        return 0
    lead = s['slow_lead']
    return int(s['slow_lags']) // 2 if lead is None else int(lead)


def slow_settings(settings):
    """The settings of the second model of a pair: the same fit on the
    decimated copy, with its own lags and the spans in samples divided by
    the decimation."""
    s = {**DEFAULTS, **settings}
    q = int(s['slow_decimate'])
    s.update(lags=int(s['slow_lags']), far_lags=(), slow_decimate=0,
             stride=max(1, int(s['stride']) // q),
             average=max(16, int(s['average']) // q))
    s.pop('model_path', None)
    return s


def fit_pair(u, y, fs, verbose=True, **settings):
    """Two models of one record, for a slow mode beside a fast one.

    The first is fit_and_linearise as it stands; give it few lags, and it
    follows the fast mode and how that mode moves within the slow cycle.
    The second is the same fit on a copy decimated by `slow_decimate`, with
    `slow_lags` lags (about 12 samples per cycle of the slow mode and 16
    lags worked on the dumbbell ringdowns); it gives the slow mode, its
    drift and its harmonics, and cannot see anything above its own half
    sample rate. The two are read together.

    slow_lead : with a measured input, the second model is given the input
    this many decimated samples ahead (default: half of slow_lags). Between
    samples that were low-pass filtered and thinned, the response at one
    sample depends on the input a few samples either side of it, not only
    on the past. A model that sees only past input makes up for that with a
    pole outside the unit circle, and its free run diverges, on a linear
    system as much as any. Ignored for responses only.

    Returns res, net, res_slow, net_slow. res_slow['decimate'] is the
    factor and res_slow['lead'] the lead; its record is
    decimated(time, u, y, factor, lead=lead)."""
    q = int({**DEFAULTS, **settings}['slow_decimate'])
    if q < 2:
        raise ValueError('fit_pair needs slow_decimate of 2 or more')
    y = np.asarray(y, float)
    free = bool({**DEFAULTS, **settings}['response_only'])
    uu = np.zeros((len(y), 0)) if free or u is None else u
    lead = slow_lead(settings)
    _, ud, yd = decimated(np.arange(len(y)), uu, y, q, lead=lead)
    if len(yd) < 500:
        raise ValueError(f'Decimated by {q}, the record has {len(yd)} '
                         f'samples; the slow model needs 500 at least.')
    say = print if verbose else (lambda *a, **k: None)
    say('Pair of models, first: the record as it is', flush=True)
    res, net = fit_and_linearise(u, y, fs, verbose=verbose, **settings)
    say(f'Pair of models, second: decimated by {q} to {fs / q:g} Hz'
        + (f', input seen {lead} samples ahead' if lead else ''), flush=True)
    res_s, net_s = fit_and_linearise(ud, yd, fs / q, verbose=verbose,
                                     **slow_settings(settings))
    res_s['decimate'], res_s['trim'], res_s['lead'] = q, PAIR_TRIM, lead
    return res, net, res_s, net_s


def split_pair(res):
    """The result arrays of a fit, as (first model, second model); the
    second is None when one model was fitted."""
    fast = {k: v for k, v in res.items() if not k.startswith(SLOW)}
    slow = {k[len(SLOW):]: v for k, v in res.items() if k.startswith(SLOW)}
    return fast, (slow or None)


def _main(job, out):
    with np.load(job, allow_pickle=False) as z:
        u, y, fs = z['u'], z['y'], float(z['fs'])
        settings = json.loads(str(z['settings']))
    model_path = settings.get('model_path')
    nets = {}
    if int(settings.get('slow_decimate', 0)) > 1:
        res, nets[''], res_s, nets['_slow'] = fit_pair(u, y, fs, **settings)
        res.update({SLOW + k: v for k, v in res_s.items()})
    else:
        res, nets[''] = fit_and_linearise(u, y, fs, **settings)
    np.savez(out, **res)
    if model_path:
        import torch
        for tag, net in nets.items():
            mp = Path(model_path)
            mp = mp.with_name(mp.stem + tag + mp.suffix)
            torch.save(net, mp)
            print(f'Model saved to {mp}')


def fit_in_subprocess(u, y, fs, on_line=print, stop=None, **settings):
    """fit_and_linearise in a child process. on_line gets each line the fit
    prints; stop() returning True ends it. Returns the result dict. With
    slow_decimate of 2 or more a pair is fitted (see fit_pair), and
    split_pair separates the two results."""
    with tempfile.TemporaryDirectory() as d:
        job, out = Path(d) / 'job.npz', Path(d) / 'result.npz'
        np.savez(job, u=np.asarray(u, float), y=np.asarray(y, float),
                 fs=float(fs), settings=json.dumps(settings))
        proc = subprocess.Popen(
            [sys.executable, '-u', str(Path(__file__).resolve()),
             str(job), str(out)],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            # UTF-8 both ends: on Windows a pipe otherwise takes the
            # console code page, and a Greek letter in a printed line
            # stops the child with UnicodeEncodeError.
            encoding='utf-8', errors='replace',
            env={**os.environ, 'PYTHONIOENCODING': 'utf-8'},
            cwd=str(Path(__file__).resolve().parent))
        tail = []
        for line in proc.stdout:
            line = line.rstrip('\n')
            tail = (tail + [line])[-25:]
            on_line(line)
            if stop is not None and stop():
                proc.kill()
                proc.wait()
                raise InterruptedError('Network fit stopped')
        if proc.wait() != 0 or not out.exists():
            raise RuntimeError('The network fit failed:\n' + '\n'.join(tail))
        with np.load(out, allow_pickle=False) as z:
            return {k: z[k] for k in z.files}


# =============================================================================
# the network as a run
# =============================================================================

class NetworkRun(CVARun):
    """A CVARun whose windows are the network's local models."""

    nn: dict = None                  # the result arrays of the fit

    @classmethod
    def from_result(cls, res, time, inputd, datout, fs, base_cfg=None,
                    in_names=None, out_names=None, spec=None, meta=None,
                    verbose=True):
        """
        res                  : from fit_and_linearise / fit_in_subprocess
        time, inputd, datout : the record the fit was made on
        base_cfg             : a CVAConfig to take the frequency range and
                               significance settings from
        """
        L = int(res['lags'])
        datout = np.asarray(datout, float)
        inputd = np.asarray(inputd, float).reshape(len(datout), -1)
        n_out = datout.shape[1]
        ny = n_out * L
        average = int(res['average'])
        cfg = replace(base_cfg) if base_cfg is not None else CVAConfig()
        cfg.lags, cfg.neighbors = L, average
        cfg.eval_stride = int(res['stride'])
        cfg.neighbor_mode, cfg.use_input = 'time', True
        cfg.ranklock, cfg.fs = ny, float(fs)
        if not cfg.freq_max:
            cfg.freq_max = fs / 2.0

        run = cls(cfg)
        run.nn = res
        run.time = np.asarray(time, float)
        run.inputd, run.datout, run.fs = inputd, datout, float(fs)
        run.n_in, run.n_out = inputd.shape[1], n_out
        run.in_names = list(in_names or [f'in {i + 1}'
                                         for i in range(run.n_in)])
        run.out_names = list(out_names or [f'out {i + 1}'
                                           for i in range(n_out)])
        run.spec, run.meta = spec, dict(meta or {})
        if spec is not None:
            run.data_file = Path(spec.input_path)
        import contextlib
        import io
        with contextlib.redirect_stdout(None if verbose else io.StringIO()):
            run.build_database()
        if cfg.neighbors >= run.n_win:
            cfg.neighbors = max(2 * ny, run.n_win // 2)

        # stored history is oldest first; the companion state newest first
        P = np.zeros((ny, ny))
        for k in range(L):
            P[k * n_out:(k + 1) * n_out,
              (L - 1 - k) * n_out:(L - k) * n_out] = np.eye(n_out)
        Jnow = np.hstack([P, np.zeros((ny, run.n_in))])
        shift = np.zeros((ny, ny))
        shift[n_out:, :ny - n_out] = np.eye(ny - n_out)

        run.windows = []
        for kw, J in zip(res['kws'], res['slopes']):
            kw = int(kw)
            Phi = shift.copy()
            Phi[:n_out] = J
            ind = run.neighbor_indices(kw)
            run.windows.append(CVAWindowResult(
                window_idx=kw, sample_idx=kw + L,
                time=float(run.time[kw + L]), rank=ny,
                eigenvalues=np.linalg.eigvals(Phi), Phi=Phi, Jnow=Jnow,
                spast=run.past_db[ind] @ P.T,
                sfuture=run.future_db[ind] @ P.T,
                indpast=ind, rank_auto=ny))
        if verbose:
            print(f'Network run: {len(run.windows)} windows, state of '
                  f'{ny} ({n_out} responses x {L} lags) in each')
        return run

    # ------------------------------------------------------------------
    def describe(self):
        r = self.nn
        steps = int(r['steps'])
        how = (f'tuned over runs of {steps} steps' if steps > 1
               and r['tuned'][1] < r['tuned'][0]
               else 'trained on one-step error')
        free = bool(int(r.get('response_only', 0)))
        if int(r.get('transient', 0)):
            where = 'fitted on the whole window (transient)'
        else:
            where = f"fitted on the first {int(r['n_fit']) / self.fs:.1f} s"
        d = np.asarray(r.get('delays', []), int)
        if len(d) and len(d) < int(r['lags']):
            lags = f"{len(d)} lags at {', '.join(map(str, d))} samples back"
        else:
            lags = f"{int(r['lags'])} lags"
        q = int(r.get('decimate', 0))
        read = ('; local models from averaged slopes'
                if str(r.get('reading', 'tangent')) == 'tangent'
                else '; local models by secant fit')
        return (f"neural network, {lags}, {how}; {where}"
                + read
                + ('; responses only, no input' if free else '')
                + (f'; slow model of a pair, on a copy decimated by {q} '
                   f'to {self.fs:g} Hz' if q > 1 else '')
                + (f", input seen {int(r['lead'])} samples ahead"
                   if q > 1 and int(r.get('lead', 0)) else ''))

    def plot_iterated_prediction(self, channel=0, iter_K=10, iter_stride=100,
                                 reanchor=True, save_path=None, dpi=150):
        """The network run on its own predictions from measured starts,
        against the single linear model: the error against how far ahead,
        and the runs themselves on one response channel."""
        import matplotlib.pyplot as plt
        r = self.nn
        fs, c = self.fs, int(np.clip(channel, 0, self.n_out - 1))
        H = np.asarray(r['horizons'])
        steps = int(r['steps'])
        fig, axes = plt.subplots(3, 1, figsize=(14, 11), dpi=dpi)
        fig.suptitle(f'Network free run — {self.out_names[c]}\n'
                     f'({self.describe()})', fontsize=12, fontweight='bold')

        ax = axes[0]
        ms = 1000 * H / fs
        ax.loglog(ms, r['err_lin'], 'o--', color='k',
                  label='single linear model')
        ax.loglog(ms, r['err_one'], 's:', color='tab:orange',
                  label='network, trained on one step')
        if steps > 1:
            ax.loglog(ms, r['err_net'], 'o-', color='tab:red',
                      label=f'network, tuned over {steps} steps')
            ax.axvline(1000 * steps / fs, color='0.5', ls=':', lw=1,
                       label='length of the tuning run')
        ax.set_xlabel("time run ahead on the model's own predictions, ms")
        ax.set_ylabel('rms error / rms response')
        where = ('the part not used in the fit' if int(r['test_from'])
                 else 'the whole record (all of it was used in the fit)')
        ax.set_title(f'Free-run error, all channels, on {where}',
                     fontsize=10, loc='left')
        ax.grid(True, which='both', alpha=0.3)
        ax.legend(fontsize=8)

        t = self.time
        if 'whole_net' in r:
            self._plot_whole_run(axes[1:], c)
            fig.tight_layout()
            if save_path:
                fig.savefig(save_path, dpi=dpi)
            return fig
        starts = np.asarray(r['trace_starts'])
        K = r['trace_net'].shape[1]
        for ax, n_show, title in (
                (axes[1], len(starts), 'every run'),
                (axes[2], 3, 'the first three runs, enlarged')):
            sel = range(min(n_show, len(starts)))
            lo = starts[0] - K // 2
            hi = starts[list(sel)[-1]] + K + K // 2
            lo, hi = max(lo, 0), min(hi, len(t))
            ax.plot(t[lo:hi], self.datout[lo:hi, c], color='tab:blue',
                    lw=0.7, label='measured')
            for i in sel:
                s0 = int(starts[i])
                tt = t[s0:s0 + K]
                ax.plot(tt, r['trace_lin'][i, :len(tt), c], color='k',
                        lw=0.8, ls='--',
                        label='single linear model, free run' if i == 0
                        else None)
                ax.plot(tt, r['trace_net'][i, :len(tt), c], color='tab:red',
                        lw=1.0, label='network, free run' if i == 0 else None)
                ax.plot(t[s0], self.datout[s0, c], 'k.', ms=4)
            ax.set_ylabel(self.out_names[c])
            ax.set_title(f'Free runs of {K} samples from measured starts '
                         f'(dots): {title}', fontsize=10, loc='left')
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=8, loc='upper right')
        axes[2].set_xlabel('time, s')
        fig.tight_layout()
        if save_path:
            fig.savefig(save_path, dpi=dpi)
        return fig


    def _plot_whole_run(self, axes, c):
        """A transient: one free run from the first samples to the end."""
        r, t, L = self.nn, self.time, int(self.nn['lags'])
        n = len(r['whole_net'])
        tt, meas = t[L:L + n], self.datout[L:L + n, c]
        drive = ('no input: the response history at the start is all the '
                 'model is given' if int(r.get('response_only', 0))
                 else 'driven by the measured input')
        short = max(min(n, 20 * L), n // 10)
        for ax, m, title in (
                (axes[0], n, f'One free run from the start to the end, '
                             f'{n} samples ({drive})'),
                (axes[1], short, 'The start of that run, enlarged')):
            ax.plot(tt[:m], meas[:m], color='tab:blue', lw=0.8,
                    label='measured')
            ax.plot(tt[:m], r['whole_lin'][:m, c], color='k', lw=0.8,
                    ls='--', label=f"single linear model, free run "
                    f"(error {float(r['whole_lin_err']):.3f})")
            ax.plot(tt[:m], r['whole_net'][:m, c], color='tab:red', lw=1.0,
                    label=f"network, free run "
                    f"(error {float(r['whole_net_err']):.3f})")
            lim = 1.3 * np.abs(meas[:m]).max()
            ax.set_ylim(-lim, lim)        # a run that diverges stays readable
            ax.set_ylabel(self.out_names[c])
            ax.set_title(title + '. Errors: rms error / rms response, all '
                         'channels, whole run', fontsize=10, loc='left')
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=8, loc='upper right')
        axes[1].set_xlabel('time, s')


if __name__ == '__main__':
    _main(sys.argv[1], sys.argv[2])
