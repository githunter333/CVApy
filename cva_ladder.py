"""
cva_ladder.py
=============
A ladder of models, and the poles they agree on.

A model with a few lags resolves only the modes that have a moderate number
of samples in each cycle: too many samples and the lags span too little of
the cycle, too few and the mode is near the half sample rate. So one record
is fitted several times, each time at half the sample rate of the last (the
rungs of the ladder) and with the same few lags. From each rung only the
poles in its own band are kept, those with between `per_cycle[0]` and
`per_cycle[1]` samples per cycle. Neighbouring rungs' bands overlap, so a
mode is seen by two or more runs; several lag counts at each rung add more.

    lad = ladder(u, y, fs)                 # the runs, poles at common times
    con = consensus(lad)                   # the poles the runs agree on
    trk = tracks(con)                      # the same, grouped into modes
    fig = plot_ladder(lad, con, trk)

Each run is a linear model fitted to a sliding window, which is quick, or
the network of cva_nn fitted once to the whole rung and read through its
secant model over the same window (network=True).

Consensus. At each time the poles of every run are grouped: a pole joins a
group if its frequency is within `tol` of the group's and its shape agrees
(MAC). A group is kept if enough of the runs whose band holds that
frequency are in it. The spread of the group is a first measure of how well
the pole is known. A pole that is an artefact of one model order or one
sample rate does not repeat from run to run and is dropped; this is the
stabilisation diagram of modal analysis, across sample rates as well as
orders, and along time.
"""
from __future__ import annotations

import pickle
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

# scikit-learn before PyTorch (cva_nn): see the note in cva_nn_run
import sklearn.cluster  # noqa: F401

from cva_nn import NarxModel
from cva_nn_run import decimated, PAIR_TRIM

__all__ = ['ladder', 'consensus', 'tracks', 'plot_ladder', 'rung_factors',
           'ladder_in_subprocess', 'describe']


def rung_factors(n, lags, window, min_windows=4):
    """Decimation factors 1, 2, 4, ... down to the last rung that still
    holds `min_windows` windows after the ends are trimmed."""
    out, q = [], 1
    while n // q - 2 * PAIR_TRIM * (q > 1) >= min_windows * window + max(lags):
        out.append(q)
        q *= 2
    return out


def _mac(a, b):
    return float(np.abs(np.vdot(a, b)) ** 2
                 / (np.vdot(a, a).real * np.vdot(b, b).real + 1e-300))


def ladder(u, y, fs, lags=(3, 4), factors=None, per_cycle=(5.0, 20.0),
           window=240, n_times=80, zeta_max=0.2, network=False, time=None,
           on_run=None, **net):
    """Fit the record at each rung and each lag count.

    u, y      : input (None for responses only) and responses (N, n_out).
    lags      : the lag counts fitted at every rung.
    factors   : decimation factors of the rungs; default 1, 2, 4, ... while
                the rung is long enough (rung_factors).
    per_cycle : a rung keeps poles with this many samples per cycle,
                fewest and most. The top rung also keeps faster ones, up
                to 2.5 samples per cycle, since no rung above it can.
    window    : samples in the sliding window at every rung, so a slow
                rung's window is long in time.
    n_times   : poles are read at this many times along the record.
    network   : fit the network of cva_nn once at each rung (keywords `net`
                go to NarxModel.fit; errors are weighted by level unless
                weight is given) and read its secant model over the window,
                in place of a linear fit to each window.
    on_run    : called with a line of text as each run finishes.

    With an input, a decimated rung sees it half its lags ahead (see
    slow_lead in cva_nn_run).

    Returns a dict: 'times' (seconds), 'n_out', 'fs', 'window', 'runs'; each
    run is a dict with 'q', 'fs', 'lags', 'band' (Hz, low and high), 'label'
    and 'modes', one entry per time as from NarxModel.local_modes, or None
    where the rung has no window at that time."""
    y = np.asarray(y, float)
    if y.ndim == 1:
        y = y[:, None]
    N, n_out = y.shape
    lags = tuple(sorted({int(v) for v in np.atleast_1d(lags)}))
    free = u is None or np.asarray(u).size == 0
    u = np.zeros((N, 0)) if free else np.asarray(u, float).reshape(N, -1)
    t = np.arange(N) / fs if time is None else np.asarray(time, float)
    window = int(window)
    if factors is None:
        factors = rung_factors(N, lags, window)
    factors = sorted({int(q) for q in factors})
    if not factors:
        raise ValueError(f'the record ({N} samples) is too short for a '
                         f'window of {window} samples')
    times = np.linspace(t[0], t[-1], int(n_times) + 2)[1:-1]
    runs = []
    for q in factors:
        for L in lags:
            lead = 0 if free or q == 1 else L // 2
            if q == 1:
                tq, uq, yq = t, u, y
            else:
                tq, uq, yq = decimated(t, u, y, q, lead=lead)
            fq, n = fs / q, len(yq)
            lo = fq / per_cycle[1]
            hi = fq / (2.5 if q == factors[0] else per_cycle[0])
            uq_ = None if free else uq
            half = window // 2
            # windows centred on each time, where one fits in this rung
            c = np.searchsorted(tq, times)
            ok = (c - half >= 0) & (c + half <= n) & (window > 4 * L)
            modes = [None] * len(times)
            if network and ok.any():
                kw = dict(hidden=64, layers=2, epochs=120, steps=10,
                          tune_epochs=20, holdout='spread', weight='level')
                kw.update(net)
                m = NarxModel.fit(uq_, yq, fq, lags=L, **kw)
                at = np.clip(c[ok], L + 2, n - 2)
                got = m.local_modes(uq_, yq, at, zeta_max=zeta_max,
                                    average=window, method='secant')
                for i, g in zip(np.flatnonzero(ok), got):
                    modes[i] = g
            else:
                for i in np.flatnonzero(ok):
                    s = slice(c[i] - half, c[i] + half)
                    us = None if free else uq[s]
                    try:
                        m = NarxModel.fit(us, yq[s], fq, lags=L, hidden=0)
                        modes[i] = m.local_modes(us, yq[s], [L + 1],
                                                 zeta_max=zeta_max)[0]
                    except np.linalg.LinAlgError:
                        pass
            label = f'{fq:g} Hz, {L} lags'
            runs.append(dict(q=q, fs=fq, lags=L, band=(lo, hi), label=label,
                             modes=modes, lead=lead,
                             window_s=window / fq))
            if on_run:
                on_run(f'  rung {label}: band {lo:.4g} to {hi:.4g} Hz, '
                       f'{int(ok.sum())} of {len(times)} times')
    return dict(times=times, n_out=n_out, fs=float(fs), window=window,
                runs=runs, network=bool(network), per_cycle=tuple(per_cycle))


def consensus(lad, tol=0.03, mac_min=0.7, min_runs=2, agree=0.5):
    """The poles the runs agree on, at each time.

    tol      : frequencies within this share of each other are one pole.
    mac_min  : and their shapes must agree this well (ignored for a single
               response, which has no shape).
    min_runs : a pole needs at least this many runs,
    agree    : and at least this share of the runs whose band holds it.

    Returns a list, one entry per time, of dicts of arrays: 'freq' and
    'zeta' (medians over the group), 'f_lo', 'f_hi', 'z_lo', 'z_hi' (the
    group's range), 'n' (runs in the group), 'of' (runs whose band holds the
    frequency), 'shape' (n_poles, n_out), and 'members', the (run, pole)
    index pairs of each group."""
    runs, n_out = lad['runs'], lad['n_out']
    out = []
    for i in range(len(lad['times'])):
        P = []                              # (freq, zeta, shape, run, pole)
        for r, run in enumerate(runs):
            m = run['modes'][i]
            if m is None:
                continue
            for k, (f, z) in enumerate(zip(m['freq'], m['zeta'])):
                if run['band'][0] <= f <= run['band'][1]:
                    P.append((float(f), float(z), m['shape'][k], r, k))
        P.sort(key=lambda p: p[0])
        groups = []
        for p in P:
            for g in reversed(groups):
                fg = np.median([v[0] for v in g])
                if p[0] > fg * (1 + tol):
                    continue
                if (abs(p[0] - fg) <= tol * fg
                        and all(v[3] != p[3] for v in g)
                        and (n_out == 1 or _mac(g[0][2], p[2]) >= mac_min)):
                    g.append(p)
                    break
            else:
                groups.append([p])
        keep = dict(freq=[], zeta=[], f_lo=[], f_hi=[], z_lo=[], z_hi=[],
                    n=[], of=[], shape=[], members=[])
        for g in groups:
            f = np.array([v[0] for v in g])
            z = np.array([v[1] for v in g])
            fm = float(np.median(f))
            able = sum(run['modes'][i] is not None
                       and run['band'][0] <= fm <= run['band'][1]
                       for run in runs)
            if len(g) < min_runs or len(g) < agree * able:
                continue
            # shapes of a group agree up to sign: turn them to the first
            ref = g[0][2]
            S = np.array([v[2] * np.exp(-1j * np.angle(np.vdot(ref, v[2])))
                          for v in g]).mean(0)
            S = S / (np.linalg.norm(S) + 1e-300)
            for key, val in (('freq', fm), ('zeta', float(np.median(z))),
                             ('f_lo', f.min()), ('f_hi', f.max()),
                             ('z_lo', z.min()), ('z_hi', z.max()),
                             ('n', len(g)), ('of', able), ('shape', S),
                             ('members', [(v[3], v[4]) for v in g])):
                keep[key].append(val)
        for key in keep:
            if key != 'members':
                keep[key] = np.array(keep[key]).reshape(
                    (len(keep['freq']), n_out) if key == 'shape' else -1)
        out.append(keep)
    return out


def tracks(con, times=None, tol=0.06, min_share=0.2):
    """Consensus poles grouped along time into modes: a chain of poles, each
    within `tol` in frequency of the track's last few. A track is kept if it
    is present at `min_share` of the times or more.

    Returns a list of dicts, lowest frequency first: 'index' (time index of
    each point), 'freq', 'zeta', 'f_lo', 'f_hi', 'n', 'of', and 'shape' (the
    mean shape of the track)."""
    open_, done = [], []
    for i, c in enumerate(con):
        used = set()
        for tr in open_:
            if i - tr['index'][-1] > max(3, len(con) // 20):
                continue
            ref = np.median(tr['freq'][-5:])
            cand = [k for k in range(len(c['freq'])) if k not in used
                    and abs(c['freq'][k] - ref) <= tol * ref]
            if not cand:
                continue
            k = min(cand, key=lambda k: abs(c['freq'][k] - ref))
            used.add(k)
            for key in ('freq', 'zeta', 'f_lo', 'f_hi', 'n', 'of'):
                tr[key].append(float(c[key][k]))
            tr['index'].append(i)
            tr['shapes'].append(c['shape'][k])
        for k in range(len(c['freq'])):
            if k not in used:
                open_.append(dict(
                    index=[i], shapes=[c['shape'][k]],
                    **{key: [float(c[key][k])] for key in
                       ('freq', 'zeta', 'f_lo', 'f_hi', 'n', 'of')}))
    for tr in open_:
        if len(tr['index']) < max(2, min_share * len(con)):
            continue
        S = np.array(tr.pop('shapes'))
        S = S * np.exp(-1j * np.angle(S @ np.conj(S[0])))[:, None]
        S = S.mean(0)
        k = np.argmax(np.abs(S))
        S = S * np.exp(-1j * np.angle(S[k]))
        tr['shape'] = S / (np.linalg.norm(S) + 1e-300)
        for key in ('freq', 'zeta', 'f_lo', 'f_hi', 'n', 'of'):
            tr[key] = np.array(tr[key])
        tr['index'] = np.array(tr['index'])
        done.append(tr)
    return sorted(done, key=lambda tr: np.median(tr['freq']))


def plot_ladder(lad, con, trk=None, title='', channels=None, fig=None,
                dpi=None):
    """The consensus display: the ladder (every run's poles, pooled over
    time, with each rung's band), the agreed poles along time with their
    spread, their damping, and the shape of each mode."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    trk = tracks(con) if trk is None else trk
    times, runs, n_out = lad['times'], lad['runs'], lad['n_out']
    fig = fig or plt.figure(figsize=(14, 10), dpi=dpi)
    g = fig.add_gridspec(2, 3, width_ratios=(1.0, 1.5, 0.8))
    a_lad = fig.add_subplot(g[:, 0])
    a_f = fig.add_subplot(g[0, 1])
    a_z = fig.add_subplot(g[1, 1], sharex=a_f)
    a_s = fig.add_subplot(g[:, 2])

    # --- the ladder: rungs up the page, frequency across
    agreed = [set() for _ in runs]          # (time, pole) pairs in a group
    for i, c in enumerate(con):
        for mem in c['members']:
            for r, k in mem:
                agreed[r].add((i, k))
    f_all = []
    for r, run in enumerate(runs):
        a_lad.plot(run['band'], [r, r], color='0.8', lw=7,
                   solid_capstyle='butt', zorder=1)
        fo, fi_, fx = [], [], []
        for i, m in enumerate(run['modes']):
            if m is None:
                continue
            for k, f in enumerate(m['freq']):
                inside = run['band'][0] <= f <= run['band'][1]
                (fi_ if (i, k) in agreed[r] else fo if inside
                 else fx).append(f)
        jit = lambda v: r + 0.28 * (np.random.default_rng(r).random(len(v))
                                    - 0.5)
        a_lad.plot(fx, jit(fx), '.', color='0.6', ms=2, zorder=2)
        a_lad.plot(fo, jit(fo), 'x', color='C1', ms=3, mew=0.6, zorder=3)
        a_lad.plot(fi_, jit(fi_), '.', color='C0', ms=3, zorder=4)
        f_all += fo + fi_
    a_lad.set_yticks(range(len(runs)))
    a_lad.set_yticklabels([run['label'] for run in runs], fontsize=8)
    a_lad.set_xscale('log')
    a_lad.set_xlabel('frequency, Hz')
    a_lad.set_title('the ladder: every run, all times', fontsize=10)
    a_lad.legend(handles=[
        Line2D([], [], color='0.8', lw=7, label="the run's band"),
        Line2D([], [], marker='.', ls='', color='C0', label='agreed pole'),
        Line2D([], [], marker='x', ls='', color='C1',
               label='in the band, not agreed'),
        Line2D([], [], marker='.', ls='', color='0.6',
               label='outside the band (not used)')],
        fontsize=7, loc='upper center', bbox_to_anchor=(0.5, -0.06), ncol=2)

    # --- agreed poles along time
    for j, tr in enumerate(trk):
        col = f'C{j % 10}'
        tt = times[tr['index']]
        lab = (f"{np.median(tr['freq']):.4g} Hz, "
               f"{100 * np.median(tr['zeta']):.2g}% "
               f"(runs {np.median(tr['n']):.0f} of "
               f"{np.median(tr['of']):.0f})")
        a_f.fill_between(tt, tr['f_lo'], tr['f_hi'], color=col, alpha=0.25,
                         lw=0)
        a_f.plot(tt, tr['freq'], '.-', color=col, ms=3, lw=0.8, label=lab)
        a_z.plot(tt, 100 * tr['zeta'], '.-', color=col, ms=3, lw=0.8,
                 label=f"{np.median(tr['freq']):.4g} Hz")
    loose_t, loose_f = [], []
    on_track = {(i, round(f, 9)) for tr in trk
                for i, f in zip(tr['index'], tr['freq'])}
    for i, c in enumerate(con):
        for f in c['freq']:
            if (i, round(float(f), 9)) not in on_track:
                loose_t.append(times[i])
                loose_f.append(f)
    a_f.plot(loose_t, loose_f, '.', color='0.6', ms=3,
             label='agreed, but not lasting')
    a_f.set_yscale('log')
    a_f.set_ylabel('frequency, Hz')
    a_f.set_title('poles the runs agree on (band: range over the runs)',
                  fontsize=10)
    a_f.legend(fontsize=7, loc='best')
    a_z.set_ylabel('damping, % of critical')
    a_z.set_xlabel('time, s')
    a_z.legend(fontsize=7, loc='best')

    # --- shapes
    names = channels or [f'response {k + 1}' for k in range(n_out)]
    wbar = 0.8 / max(len(trk), 1)
    for j, tr in enumerate(trk):
        a_s.barh(np.arange(n_out) + j * wbar, np.real(tr['shape']), wbar,
                 color=f'C{j % 10}',
                 label=f"{np.median(tr['freq']):.4g} Hz")
    a_s.set_yticks(np.arange(n_out) + 0.4 - wbar / 2)
    a_s.set_yticklabels(names, fontsize=8)
    a_s.axvline(0, color='k', lw=0.5)
    a_s.invert_yaxis()
    a_s.set_xlabel('shape (real part, unit length)')
    a_s.set_title('mode shapes', fontsize=10)
    if trk:
        a_s.legend(fontsize=7)
    kind = 'network' if lad['network'] else 'linear fits to a sliding window'
    fig.suptitle((title + ': ' if title else '') + f'ladder of {len(runs)} '
                 f'runs ({kind}; window {lad["window"]} samples at each '
                 f'rung)', fontsize=11)
    fig.tight_layout()
    return fig


def describe(lad, trk):
    """The modes found, as lines of text."""
    kind = 'network' if lad['network'] else 'linear fits to a sliding window'
    out = [f"Ladder: {len(lad['runs'])} runs ({kind}), "
           f"{lad['runs'][0]['fs']:g} down to {lad['runs'][-1]['fs']:g} Hz; "
           f"{len(trk)} modes agreed"]
    n = len(lad['times'])
    for tr in trk:
        k = max(1, min(5, len(tr['freq']) // 2))
        out.append(
            f"  {np.median(tr['freq']):10.4g} Hz "
            f"({tr['freq'][:k].mean():.4g} -> {tr['freq'][-k:].mean():.4g}), "
            f"damping {100 * np.median(tr['zeta']):.2f}%, "
            f"at {len(tr['index'])} of {n} times, "
            f"runs {np.median(tr['n']):.0f} of {np.median(tr['of']):.0f}, "
            f"spread {np.median(tr['f_hi'] - tr['f_lo']):.3g} Hz")
    return out


def ladder_in_subprocess(u, y, fs, on_line=print, stop=None, **settings):
    """ladder() in a child process (the network needs PyTorch, which is kept
    out of the GUI's process). on_line gets each line printed; stop()
    returning True ends it. Returns the ladder dict."""
    with tempfile.TemporaryDirectory() as d:
        job, out = Path(d) / 'job.pkl', Path(d) / 'result.pkl'
        with open(job, 'wb') as f:
            pickle.dump(dict(u=u, y=np.asarray(y, float), fs=float(fs),
                             settings=settings), f)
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
                raise InterruptedError('Ladder stopped')
        if proc.wait() != 0 or not out.exists():
            raise RuntimeError('The ladder failed:\n' + '\n'.join(tail))
        with open(out, 'rb') as f:
            return pickle.load(f)


if __name__ == '__main__':
    with open(sys.argv[1], 'rb') as f:
        job = pickle.load(f)
    lad = ladder(job['u'], job['y'], job['fs'], on_run=print,
                 **job['settings'])
    with open(sys.argv[2], 'wb') as f:
        pickle.dump(lad, f)
