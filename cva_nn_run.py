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
                n_traces=40, seed=0)


# =============================================================================
# the fit (needs PyTorch; run in the subprocess)
# =============================================================================

def fit_and_linearise(u, y, fs, verbose=True, **settings):
    """Fit the network to the first part of the record, tune it over a short
    run, and linearise it at the sweep's window positions.

    Returns a dict of plain arrays (what NetworkRun.from_result needs)."""
    from cva_nn import NarxModel            # loads scikit-learn, then PyTorch
    s = {**DEFAULTS, **settings}
    L, steps = int(s['lags']), int(s['steps'])
    y = np.asarray(y, float)
    u = np.asarray(u, float).reshape(len(y), -1)
    N = len(y)
    ntr = int(np.clip(round(s['fit_fraction'] * N), 20 * L, N))
    say = print if verbose else (lambda *a, **k: None)

    say(f'Network fit: {N} samples, {y.shape[1]} responses, {u.shape[1]} '
        f'input(s); fitted on the first {ntr / fs:.1f} s', flush=True)
    lin = NarxModel.fit(u[:ntr], y[:ntr], fs, lags=L, hidden=0)
    say('  training on one-step error ...', flush=True)
    net = NarxModel.fit(u[:ntr], y[:ntr], fs, lags=L, hidden=int(s['hidden']),
                        layers=int(s['layers']), epochs=int(s['epochs']),
                        seed=int(s['seed']), verbose=verbose)

    # the part the models have not seen, or the whole record if all was used
    lo = ntr if N - ntr > 4 * max(s['horizons']) else 0
    ut, yt = u[lo:], y[lo:]
    H = [int(h) for h in s['horizons'] if h < len(yt) // 4]
    res = dict(lags=L, steps=steps, fs=float(fs), n_fit=ntr, test_from=lo,
               horizons=np.array(H))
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
    res['slopes'] = net.averaged_slopes(u, y, at, average)
    res['slopes_lin'] = lin.local_slopes(u, y, at[:1])[0]

    say('  free-run error (rms error / rms response):')
    say('    ' + f"{'samples ahead':>22}" + ''.join(f'{h:>9d}' for h in H))
    for name, key in (('single linear model', 'err_lin'),
                      ('network, one step', 'err_one'),
                      (f'tuned over {steps} steps', 'err_net')):
        say('    ' + f'{name:>22}' + ''.join(f'{v:>9.4f}' for v in res[key]))
    say('Network fit done.', flush=True)
    return res, net


def _main(job, out):
    with np.load(job, allow_pickle=False) as z:
        u, y, fs = z['u'], z['y'], float(z['fs'])
        settings = json.loads(str(z['settings']))
    res, net = fit_and_linearise(u, y, fs, **settings)
    np.savez(out, **res)
    model_path = settings.get('model_path')
    if model_path:
        import torch
        torch.save(net, model_path)
        print(f'Model saved to {model_path}')


def fit_in_subprocess(u, y, fs, on_line=print, stop=None, **settings):
    """fit_and_linearise in a child process. on_line gets each line the fit
    prints; stop() returning True ends it. Returns the result dict."""
    with tempfile.TemporaryDirectory() as d:
        job, out = Path(d) / 'job.npz', Path(d) / 'result.npz'
        np.savez(job, u=np.asarray(u, float), y=np.asarray(y, float),
                 fs=float(fs), settings=json.dumps(settings))
        proc = subprocess.Popen(
            [sys.executable, '-u', str(Path(__file__).resolve()),
             str(job), str(out)],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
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
        return (f"neural network, {int(r['lags'])} lags, {how}; fitted on "
                f"the first {int(r['n_fit']) / self.fs:.1f} s")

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

        starts = np.asarray(r['trace_starts'])
        K = r['trace_net'].shape[1]
        t = self.time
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


if __name__ == '__main__':
    _main(sys.argv[1], sys.argv[2])
