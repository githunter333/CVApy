"""
cva_coupling.py

Frequency against amplitude, and coupling between modes, for the modes a
ladder of models has agreed on (cva_ladder).

Two signs of a nonlinear structure in a decaying record:

Softening or hardening. A mode's frequency follows its own amplitude. The
ladder gives each mode's frequency along time; here it is set against the
mode's amplitude at the same time, with its damping.

Coupling. A fast mode's frequency follows the motion of a slow mode within
each slow cycle, when the slow motion changes the stiffness the fast mode
sees (a joint opening and closing as the structure rocks). The ladder's
window is longer than a slow cycle and averages this away, so the fast
mode's frequency is taken moment by moment from the record: the responses
are projected onto the mode's shape, filtered to a band about its frequency,
and the rate of change of phase of that signal is its frequency. This is
set against the slow mode's signal at the same moment. The fit allows any
phase between the two, since the frequency may follow the slow mode's
displacement or its velocity.

    res = amplitude_and_coupling(time, y, fs, lad, trk)
    fig = plot_amplitude(res, 'ID1-LC1')
    print('\n'.join(describe_amplitude(res)))
"""
from __future__ import annotations

import numpy as np

__all__ = ['amplitude_and_coupling', 'plot_amplitude', 'describe_amplitude']

RATIO = 2.5          # a fast mode is at least this many times the slow one
STRONG = 0.5         # correlation from which a pair is called coupled
SWING = 5e-4         # ... and its swing is at least this share of the frequency
ZETA_MAX = 0.05      # a mode more damped than this is not read for amplitude


def _weights(shape):
    """Real weights that pick a mode out of the responses: its shape,
    turned so that as much of it as possible is real."""
    s = np.asarray(shape, complex)
    w = np.real(s * np.exp(-0.5j * np.angle(np.sum(s * s))))
    return w / (np.linalg.norm(w) + 1e-300)


def _half_band(freqs, k):
    """Half width of the pass band for mode k: wide enough for its changes
    of frequency, narrow enough to leave its neighbours out."""
    f = freqs[k]
    gaps = [abs(f - g) for i, g in enumerate(freqs) if i != k]
    half = min(0.18 * f, 0.6 * min(gaps)) if gaps else 0.18 * f
    return max(half, 0.04 * f)


def _limits(f, half, fs):
    return max(f - half, 0.2 * f), min(f + half, 0.45 * fs)


def _modal(y, shape, lo, hi, fs):
    """A mode's part of the responses, as an analytic signal."""
    from scipy.signal import butter, hilbert, sosfiltfilt
    sos = butter(3, (lo, hi), btype='band', fs=fs, output='sos')
    return hilbert(sosfiltfilt(sos, y @ _weights(shape)))


def _inst_freq(z, fs):
    return np.gradient(np.unwrap(np.angle(z))) * fs / (2 * np.pi)


def _mean_over(x, n):
    from scipy.ndimage import uniform_filter1d
    return uniform_filter1d(x, max(int(round(n)), 1), mode='nearest')


def amplitude_and_coupling(time, y, fs, lad, trk, ratio=RATIO,
                           floor=0.02):
    """Frequency against amplitude for each agreed mode, and the coupling
    of each fast mode's frequency to each slower mode's motion.

    time, y : the record the ladder was fitted to (seconds; N by n_out).
    lad, trk: from cva_ladder.ladder and cva_ladder.tracks.
    ratio   : pairs are examined where the fast mode's frequency is at
              least this many times the slow one's.
    floor   : a moment is used while the fast mode's amplitude is above
              this share of its largest, where its frequency is readable.

    Returns a dict: 'modes', one per track, with 'freq' (median, Hz),
    'band', 'signal' and 'envelope' (the mode's part of the response and
    its amplitude, in the units of the responses), 't', 'f', 'amp' (the
    mode's frequency from the record, averaged over 'span' seconds, and
    its amplitude at the same times), 't_lad', 'f_lad', 'zeta_lad',
    'amp_lad' (the ladder's frequency and damping, with the amplitude at
    its times), 'clear' (False for a weak or heavily damped mode, which is
    not read for amplitude or used as the slow mode of a pair), 'change' (frequency at the loudest quarter of the times
    less that at the quietest, % of the latter) and 'rank' (rank
    correlation of frequency with amplitude; negative is softening);
    'pairs', one per fast and slow mode, with 'fast', 'slow' (indices),
    'r' (correlation of the fast frequency's swing with the slow motion),
    'gain' (Hz per unit of the slow mode's signal, which is the responses
    projected on its shape at unit length), 'phase' (degrees; 0 or 180 is in
    step with the slow signal, 90 a quarter cycle from it), 'swing' (Hz,
    at the start of the part used) and the traces 't', 'dev', 'fit',
    'motion'; and 'time', 'fs'."""
    from scipy.stats import spearmanr
    time = np.asarray(time, float)
    y = np.asarray(y, float)
    if y.ndim == 1:
        y = y[:, None]
    y = y - y.mean(0)
    freqs = [float(np.median(tr['freq'])) for tr in trk]
    # a weak or heavily damped track has no steady frequency to follow
    # (a fast mode may be gone early in the record, so the length of the
    # track is not held against it)
    clear = [len(tr['index']) >= 6 and float(np.mean(np.sort(
        tr['zeta'])[:max(len(tr['zeta']) // 3, 1)])) < ZETA_MAX
        for tr in trk]
    modes = []
    for k, tr in enumerate(trk):
        half = _half_band(freqs, k)
        lo, hi = _limits(freqs[k], half, fs)
        z = _modal(y, tr['shape'], lo, hi, fs)
        q, env = z.real, np.abs(z)
        f_inst = _inst_freq(z, fs)
        # The frequency against amplitude: the moment-by-moment frequency
        # averaged, weighted by energy, over a span that holds several of
        # the mode's cycles and two of any slower mode that may swing it.
        slower = [g for g, c in zip(freqs, clear)
                  if c and g * ratio <= freqs[k]]
        span = max(8.0 / freqs[k], 2.0 / min(slower) if slower else 0.0)
        n = max(int(round(span * fs)), 3)
        e2 = _mean_over(env ** 2, n)
        f_avg = _mean_over(env ** 2 * f_inst, n) / (e2 + 1e-300)
        a_avg = np.sqrt(e2)
        # read where the ladder has the mode, clear of the ends, and while
        # it is above the floor
        t_l = np.asarray(lad['times'])[tr['index']]
        at = np.arange(n, len(q) - n, max(n // 2, 1))
        at = at[(time[at] >= t_l[0]) & (time[at] <= t_l[-1])
                & (a_avg[at] > floor * a_avg[n:-n].max())
                & (f_avg[at] > lo) & (f_avg[at] < hi)]
        if len(at) < 4:                      # too short a stretch: the
            at = np.searchsorted(time, t_l).clip(0, len(q) - 1)   # ladder's
        amp, f = a_avg[at], f_avg[at]
        n4 = max(len(f) // 4, 1)
        order = np.argsort(amp)
        quiet, loud = f[order[:n4]].mean(), f[order[-n4:]].mean()
        rank = (float(spearmanr(amp, f)[0])
                if len(f) > 3 and np.ptp(amp) > 0 and np.ptp(f) > 0
                else np.nan)
        modes.append(dict(freq=freqs[k], band=(lo, hi), half=half, signal=q,
                          analytic=z, envelope=env, f_inst=f_inst,
                          t=time[at], f=f, amp=amp, span=span,
                          clear=bool(clear[k]),
                          t_lad=t_l, f_lad=np.asarray(tr['freq']),
                          zeta_lad=np.asarray(tr['zeta']),
                          amp_lad=np.interp(t_l, time, a_avg),
                          quiet=float(quiet),
                          change=100 * (loud - quiet) / quiet,
                          rank=rank, a_range=(float(amp.min()),
                                              float(amp.max()))))

    pairs = []
    for j, mf in enumerate(modes):
        for i, ms in enumerate(modes):
            if mf['freq'] < ratio * ms['freq'] or not ms['clear'] \
                    or not mf['clear']:
                continue
            # The fast mode's band must hold what the slow mode does to it:
            # sidebands one slow frequency either side, and further out
            # when the swing is large. Widened once the swing is known.
            half = max(mf['half'], 1.6 * ms['freq'])
            for _ in range(3):
                half = min(half, 0.4 * mf['freq'])
                out = _pair(time, y, fs, trk[j]['shape'], mf, ms, half,
                            floor)
                need = ms['freq'] + 1.2 * (out['swing']
                                           if np.isfinite(out['swing'])
                                           else 0.0)
                if need <= half or half >= 0.4 * mf['freq']:
                    break
                half = need
            out.update(fast=j, slow=i, half=half)
            pairs.append(out)
    return dict(modes=modes, pairs=pairs, time=time, fs=float(fs))


def _pair(time, y, fs, shape, mf, ms, half, floor):
    """One fast and slow pair: the fast mode's frequency, moment by moment
    in a band of the given half width, against the slow mode's signal."""
    if half > mf['half']:
        z = _modal(y, shape, *_limits(mf['freq'], half, fs), fs)
    else:
        z = mf['analytic']
    env = np.abs(z)
    f_inst = _mean_over(_inst_freq(z, fs), fs / mf['freq'])  # a fast cycle
    per = fs / ms['freq']                                    # a slow cycle
    dev = f_inst - _mean_over(f_inst, per)
    ok = env > floor * env.max()
    ok &= ms['envelope'] > 0.05 * ms['envelope'].max()
    edge = int(2 * per)
    ok[:edge] = False
    ok[-edge:] = False
    # wild values where the fast signal passes through nothing
    ok &= np.abs(dev) < 0.5 * mf['freq']
    out = dict(r=np.nan, gain=np.nan, phase=np.nan, swing=np.nan,
               n_cycles=float(ok.sum() / per))
    if ok.sum() >= 5 * per:
        zs = ms['analytic'][ok]
        X = np.column_stack([zs.real, zs.imag])
        c = np.linalg.lstsq(X, dev[ok], rcond=None)[0]
        fit = X @ c
        gain = float(np.hypot(*c))
        first = np.nonzero(ok)[0][:int(5 * per)]
        out.update(
            r=float(np.corrcoef(fit, dev[ok])[0, 1]), gain=gain,
            phase=float(np.degrees(np.arctan2(c[1], c[0]))),
            swing=gain * float(ms['envelope'][first].mean()),
            t=time[ok], dev=dev[ok], fit=fit,
            motion=fit / (gain + 1e-300))
    return out


def _coupled(p, fast, strong=STRONG):
    return p['r'] >= strong and p['swing'] >= SWING * fast['freq']


def describe_amplitude(res, strong=STRONG):
    """The findings as lines of text."""
    out = ['Frequency against amplitude (loudest quarter of the times less '
           'the quietest):']
    for m in res['modes']:
        if not m['clear']:
            out.append(f"  {m['freq']:10.4g} Hz: not read (weak or heavily "
                       f"damped)")
            continue
        word = ('softening' if m['change'] < 0 else 'hardening')
        sure = np.isfinite(m['rank']) and abs(m['rank']) >= 0.5
        out.append(
            f"  {m['freq']:10.4g} Hz: {m['change']:+.2f}% over amplitude "
            f"{m['a_range'][0]:.3g} to {m['a_range'][1]:.3g}, rank "
            f"correlation {m['rank']:+.2f}"
            + (f" ({'slight ' if abs(m['change']) < 0.1 else ''}{word})"
               if sure else ' (no clear trend)'))
    done = [p for p in res['pairs'] if np.isfinite(p['r'])]
    if not done:
        out.append('Coupling: no fast and slow pair of modes long enough '
                   'to examine.')
        return out
    out.append('Coupling (a fast mode\'s frequency following a slow mode\'s '
               'motion within each cycle):')
    for p in sorted(done, key=lambda p: -p['r']):
        mf, ms = res['modes'][p['fast']], res['modes'][p['slow']]
        out.append(
            f"  {mf['freq']:8.4g} Hz with {ms['freq']:.4g} Hz: correlation "
            f"{p['r']:.2f}, {p['gain']:.3g} Hz per unit, swing "
            f"{p['swing']:.3g} Hz at the start, phase {p['phase']:.0f} deg"
            + ('  <- coupled' if _coupled(p, mf, strong) else ''))
    return out


def plot_amplitude(res, title='', fig=None, dpi=None, strong=STRONG):
    """The page: each mode's frequency and damping against its amplitude;
    the grid of coupling between fast and slow modes; and, for the most
    strongly coupled pair, the fast mode's frequency against the slow
    motion and a stretch of both along time."""
    import matplotlib.pyplot as plt
    modes, pairs = res['modes'], res['pairs']
    fig = fig or plt.figure(figsize=(14, 10), dpi=dpi)
    g = fig.add_gridspec(2, 3, width_ratios=(1.15, 1.0, 1.0))
    a_f = fig.add_subplot(g[0, 0])
    a_z = fig.add_subplot(g[1, 0], sharex=a_f)
    a_g = fig.add_subplot(g[0, 1])
    a_s = fig.add_subplot(g[0, 2])
    a_t = fig.add_subplot(g[1, 1:])
    col = plt.cm.tab10(np.arange(len(modes)) % 10)

    # --- frequency and damping against amplitude
    for m, c in zip(modes, col):
        if not m['clear']:
            continue
        lab = f"{m['freq']:.4g} Hz ({m['change']:+.2f}%)"
        a_f.semilogx(m['amp'], 100 * (m['f'] / m['quiet'] - 1), '.-', ms=4,
                     lw=1.0, color=c, label=lab)
        a_f.semilogx(m['amp_lad'], 100 * (m['f_lad'] / m['quiet'] - 1), 'x',
                     ms=3, color=c, alpha=0.35)
        a_z.semilogx(m['amp_lad'], 100 * m['zeta_lad'], '.', ms=4,
                     color=c, label=f"{m['freq']:.4g} Hz")
    a_f.axhline(0, color='0.6', lw=0.6)
    a_f.set_ylabel('frequency, % from its value at low amplitude')
    a_f.set_title('frequency against the mode\'s own amplitude (falling to '
                  'the right:\nsoftening). Lines: from the record; '
                  'crosses: the ladder', fontsize=10)
    a_z.set_ylabel('damping from the ladder, % of critical')
    a_z.set_xlabel('amplitude of the mode (units of the responses)')
    for a in (a_f, a_z):
        a.grid(alpha=0.3, which='both')
        if any(m['clear'] for m in modes):
            a.legend(fontsize=7, loc='best')
    # the scale is set by the bulk of the points, not by a stray one
    shown = [m for m in modes if m['clear']]
    v = np.concatenate([100 * (m['f'] / m['quiet'] - 1)
                        for m in shown]) if shown else np.zeros(1)
    lim = max(1.5 * np.abs(v).max(), 0.2)
    zl = np.concatenate([100 * m['zeta_lad'] for m in shown]) \
        if shown else np.zeros(1)
    a_z.set_ylim(min(0, zl.min()), max(2.5 * np.percentile(zl, 75), 0.5))
    a_f.set_ylim(-lim, lim)

    # --- the grid of coupling
    n = len(modes)
    R = np.full((n, n), np.nan)
    for p in pairs:
        R[p['fast'], p['slow']] = p['r']
    im = a_g.imshow(np.ma.masked_invalid(R), vmin=0, vmax=1, cmap='YlOrRd',
                    origin='lower', aspect='auto')
    for (j, i), r in np.ndenumerate(R):
        if np.isfinite(r):
            a_g.text(i, j, f'{r:.2f}', ha='center', va='center', fontsize=8,
                     color='w' if r > 0.6 else 'k',
                     fontweight='bold' if r >= strong else 'normal')
    for p in pairs:                       # a box about each coupled pair
        if np.isfinite(p['r']) and _coupled(p, modes[p['fast']], strong):
            a_g.add_patch(plt.Rectangle((p['slow'] - 0.5, p['fast'] - 0.5),
                                        1, 1, fill=False, ec='k', lw=2))
    names = [f"{m['freq']:.4g}" for m in modes]
    a_g.set_xticks(range(n))
    a_g.set_xticklabels(names, rotation=60, fontsize=8)
    a_g.set_yticks(range(n))
    a_g.set_yticklabels(names, fontsize=8)
    a_g.set_xlabel('slow mode, Hz')
    a_g.set_ylabel('fast mode, Hz')
    a_g.set_title('coupling: correlation of the fast mode\'s frequency\n'
                  'with the slow mode\'s motion (boxed: coupled)',
                  fontsize=10)
    fig.colorbar(im, ax=a_g, fraction=0.046, pad=0.03)

    # --- the most strongly coupled pair
    done = [p for p in pairs if np.isfinite(p['r'])]
    if done:
        p = max(done, key=lambda p: p['r'])
        mf, ms = modes[p['fast']], modes[p['slow']]
        motion = p['motion']              # slow motion at the fitted phase
        k = np.linspace(0, len(motion) - 1, min(len(motion), 6000)).astype(int)
        a_s.plot(motion[k], p['dev'][k], '.', ms=2, color='0.45',
                 label='each moment')
        x = np.array([motion.min(), motion.max()])
        a_s.plot(x, p['gain'] * x, 'r-', lw=1.4,
                 label=f"{p['gain']:.3g} Hz per unit")
        a_s.set_xlabel(f"motion of the {ms['freq']:.4g} Hz mode at the "
                       f"fitted phase ({p['phase']:.0f} deg)")
        a_s.set_ylabel(f"{mf['freq']:.4g} Hz mode: frequency about its "
                       f"mean, Hz")
        a_s.set_title(f"strongest pair: {mf['freq']:.4g} Hz with "
                      f"{ms['freq']:.4g} Hz, correlation {p['r']:.2f}"
                      + ('' if _coupled(p, mf, strong)
                         else ' (weak or small)'),
                      fontsize=10)
        a_s.legend(fontsize=8, loc='best')
        a_s.grid(alpha=0.3)
        # a stretch of both along time: the first slow cycles of the part used
        per = 1.0 / ms['freq']
        sel = p['t'] <= p['t'][0] + 12 * per
        a_t.plot(p['t'][sel], p['dev'][sel], color='0.3', lw=1.0,
                 label=f"frequency of the {mf['freq']:.4g} Hz mode, from "
                       f"its mean over a slow cycle")
        a_t.plot(p['t'][sel], p['fit'][sel], 'r-', lw=1.2,
                 label=f"{p['gain']:.3g} Hz per unit x motion of the "
                       f"{ms['freq']:.4g} Hz mode")
        a_t.set_xlabel('time, s')
        a_t.set_ylabel('Hz')
        a_t.set_title(f"the same pair along time (first 12 cycles of the "
                      f"slow mode; swing {p['swing']:.3g} Hz at the start)",
                      fontsize=10)
        a_t.legend(fontsize=8, loc='upper right')
        a_t.grid(alpha=0.3)
    else:
        for a in (a_s, a_t):
            a.text(0.5, 0.5, 'no fast and slow pair of modes\nlong enough '
                   'to examine', ha='center', va='center',
                   transform=a.transAxes, color='0.4')
            a.set_xticks([])
            a.set_yticks([])
    fig.suptitle((title + ': ' if title else '')
                 + 'frequency against amplitude, and coupling between modes',
                 fontsize=11)
    fig.tight_layout()
    return fig
