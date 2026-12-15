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

__all__ = ['amplitude_and_coupling', 'plot_amplitude', 'describe_amplitude',
           'select_pair']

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


def _decay(time, y, fs, lad, trk, ratio=RATIO, floor=0.02):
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
    return dict(kind='decay', modes=modes, pairs=pairs, time=time,
                fs=float(fs))


def amplitude_and_coupling(time, y, fs, lad, trk, u=None, method='auto',
                           **kw):
    """Frequency against amplitude for each agreed mode, and the coupling
    of each fast mode to each slower one.

    method : 'decay' reads each mode's frequency from the record moment by
             moment, which suits a free decay (see _decay). 'random' fits
             a model to the samples at each level of amplitude, which
             suits a record driven throughout (see _random). 'auto' takes
             'decay' for responses alone that die away, 'random' otherwise.
    u      : the measured input, if any; used by 'random'.

    The result's 'kind' says which was used."""
    y2 = np.asarray(y, float).reshape(len(y), -1)
    free = u is None or np.asarray(u).size == 0
    if method == 'auto':
        n4 = max(len(y2) // 4, 1)
        dies = (y2[-n4:].std() < 0.5 * y2[:n4].std())
        method = 'decay' if free and dies else 'random'
    if method == 'decay':
        return _decay(time, y, fs, lad, trk, **kw)
    return _random(time, None if free else u, y, fs, lad, trk, **kw)


# =============================================================================
# a record driven throughout: models fitted to the samples at each level
# =============================================================================

def _binned_poles(X, Y, key, n_out, lags, fs, f_ref, bins=8, parts=5,
                  tol=0.08):
    """The mode near f_ref from a linear model fitted to the rows of each
    bin of `key` (bins of equal count). Returns the bins' median key,
    frequency, damping and the standard errors of the two, found by
    leaving out each of `parts` stretches of the bin in turn; NaN where the
    mode is not found. None if there are too few rows."""
    n_x = X.shape[1] + 1
    bins = int(min(bins, len(X) // (25 * n_x * parts)))
    if bins < 3:
        return None
    sc = np.r_[X.std(0) + 1e-300, 1.0]
    Xs = np.column_stack([X, np.ones(len(X))]) / sc
    ny = n_out * lags
    comp = np.zeros((ny, ny))
    comp[n_out:, :ny - n_out] = np.eye(ny - n_out)

    def mode(rows):
        # least squares on the rows themselves: forming X'X would lose a
        # weak mode beside a strong one
        try:
            c = np.linalg.lstsq(Xs[rows], Y[rows], rcond=None)[0].T / sc
        except np.linalg.LinAlgError:
            return np.nan, np.nan
        C = comp.copy()
        C[:n_out] = c[:, :ny]
        lam = np.linalg.eigvals(C)
        lam = lam[lam.imag > 0]
        if not len(lam):
            return np.nan, np.nan
        sp = np.log(lam) * fs
        f, z = np.abs(sp) / (2 * np.pi), -sp.real / np.abs(sp)
        k = np.argmin(np.abs(f - f_ref) + 1e3 * (np.abs(z) > 0.2))
        if abs(f[k] - f_ref) > tol * f_ref or abs(z[k]) > 0.2:
            return np.nan, np.nan
        return float(f[k]), float(z[k])

    edges = np.quantile(key, np.linspace(0, 1, bins + 1))
    out = []
    for b in range(bins):
        rows = np.flatnonzero((key >= edges[b]) & (key <= edges[b + 1]))
        f, z = mode(rows)
        cut = np.array_split(rows, parts)              # in order of time
        jk = np.array([mode(np.concatenate(cut[:j] + cut[j + 1:]))
                       for j in range(parts)])
        se = np.sqrt((parts - 1) / parts
                     * ((jk - jk.mean(0)) ** 2).sum(0))
        out.append((np.median(key[rows]), f, z, se[0], se[1]))
    return np.array(out).T


def _trend(x, f, se):
    """Weighted straight line through f against x: slope and its standard
    error (from the points' own errors, widened if they scatter more)."""
    ok = np.isfinite(f) & np.isfinite(se) & np.isfinite(x)
    if ok.sum() < 3:
        return np.nan, np.nan
    w = 1.0 / np.maximum(se[ok], 1e-3 * np.nanmedian(se[ok]) + 1e-300) ** 2
    A = np.column_stack([np.ones(ok.sum()), x[ok]])
    cov = np.linalg.inv(A.T @ (A * w[:, None]))
    c = cov @ (A.T @ (w * f[ok]))
    chi = float((w * (f[ok] - A @ c) ** 2).sum() / max(ok.sum() - 2, 1))
    return float(c[1]), float(np.sqrt(cov[1, 1] * max(chi, 1.0)))


def _random(time, u, y, fs, lad, trk, ratio=RATIO, lags=4, bins=8):
    """As amplitude_and_coupling, for a record driven throughout. The
    response at any moment is then mostly forced, and a mode's frequency
    cannot be read from the phase of its signal. Instead the record is cut
    at the sample rate where the mode has 8 to 16 samples a cycle, the
    samples are sorted by the mode's amplitude at the time into `bins` of
    equal count, and a linear model with `lags` lags (and the input, if
    measured) is fitted to each bin; its pole gives the mode's frequency
    and damping at that amplitude. For coupling the samples are sorted by
    the slow mode's signal instead, and the fast mode's frequency is read
    in each bin; a straight line and a parabola are fitted, since the
    frequency may follow the slow motion itself or only its size.

    The result has kind 'random'. 'modes': 'freq', 'clear', 'amp', 'f',
    'f_se', 'zeta', 'zeta_se' (per bin), 'slope' and 'slope_se' (% change
    in frequency for each doubling of amplitude), 'z_slope', 'z_slope_se'
    (damping, % of critical per doubling), 'change' (last bin less the
    first, %), 'envelope'. 'pairs': 'fast', 'slow', 'x' (slow signal),
    'f', 'f_se', 'gain' (Hz per unit), 'curve' (Hz per unit squared), 't'
    (the larger of the two coefficients over its standard error), 'even'
    (True when the parabola is the surer), 'swing' (Hz, range of the
    fitted curve over the bins), 'fit'."""
    from cva_nn import regressors
    from cva_nn_run import decimated
    time = np.asarray(time, float)
    y = np.asarray(y, float)
    if y.ndim == 1:
        y = y[:, None]
    y = y - y.mean(0)
    n_out = y.shape[1]
    freqs = [float(np.median(tr['freq'])) for tr in trk]
    clear = [len(tr['index']) >= 6 and float(np.mean(np.sort(
        tr['zeta'])[:max(len(tr['zeta']) // 3, 1)])) < ZETA_MAX
        for tr in trk]
    rungs = {}

    def rung(f):
        """The record at the rate that gives f 8 to 16 samples a cycle."""
        q = 1
        while fs / (2 * q) / f >= 8 and len(y) // (2 * q) > 2000:
            q *= 2
        if q not in rungs:
            lead = 0 if (u is None or q == 1) else lags // 2
            if q == 1:
                tq, uq, yq = time, u, y
            else:
                tq, uq, yq = decimated(
                    time, np.zeros((len(y), 0)) if u is None else u, y, q,
                    lead=lead)
                uq = None if u is None else uq
            X, Y, tgt = regressors(uq, yq, lags)
            rungs[q] = (tq[tgt], X, Y, fs / q)
        return rungs[q]

    modes = []
    for k, tr in enumerate(trk):
        half = _half_band(freqs, k)
        z = _modal(y, tr['shape'], *_limits(freqs[k], half, fs), fs)
        env = _mean_over(np.abs(z), 8 * fs / freqs[k])
        m = dict(freq=freqs[k], half=half, signal=z.real, analytic=z,
                 envelope=env, clear=bool(clear[k]), change=np.nan,
                 slope=np.nan, slope_se=np.nan, z_slope=np.nan,
                 z_slope_se=np.nan)
        if m['clear']:
            tq, X, Y, fq = rung(freqs[k])
            got = _binned_poles(X, Y, np.interp(tq, time, env), n_out, lags,
                                fq, freqs[k], bins=bins)
            if got is None or np.isfinite(got[1]).sum() < 3:
                m['clear'] = False
            else:
                amp, f, zt, f_se, z_se = got
                ok = np.isfinite(f)
                base = f[ok][0]
                sl, se = _trend(np.log2(amp), 100 * (f / base - 1),
                                100 * f_se / base)
                zs, zse = _trend(np.log2(amp), 100 * zt, 100 * z_se)
                m.update(amp=amp, f=f, zeta=zt, f_se=f_se, zeta_se=z_se,
                         quiet=float(base), slope=sl, slope_se=se,
                         z_slope=zs, z_slope_se=zse,
                         change=100 * (f[ok][-1] / base - 1),
                         a_range=(float(amp[0]), float(amp[-1])))
        modes.append(m)

    pairs = []
    for j, mf in enumerate(modes):
        for i, ms in enumerate(modes):
            if mf['freq'] < ratio * ms['freq'] or not ms['clear'] \
                    or not mf['clear']:
                continue
            tq, X, Y, fq = rung(mf['freq'])
            got = _binned_poles(X, Y, np.interp(tq, time, ms['signal']),
                                n_out, lags, fq, mf['freq'], bins=bins)
            out = dict(fast=j, slow=i, t=np.nan, swing=np.nan, gain=np.nan,
                       curve=np.nan, even=False)
            if got is not None and np.isfinite(got[1]).sum() >= 4:
                x, f, _, f_se, _ = got
                ok = np.isfinite(f) & np.isfinite(f_se)
                w = 1.0 / np.maximum(f_se[ok],
                                     1e-3 * np.median(f_se[ok]) + 1e-300) ** 2
                A = np.column_stack([np.ones(ok.sum()), x[ok], x[ok] ** 2])
                cov = np.linalg.inv(A.T @ (A * w[:, None]))
                c = cov @ (A.T @ (w * f[ok]))
                chi = float((w * (f[ok] - A @ c) ** 2).sum()
                            / max(ok.sum() - 3, 1))
                se = np.sqrt(np.diag(cov) * max(chi, 1.0))
                tt = np.abs(c[1:]) / se[1:]
                fit = c[0] + c[1] * x + c[2] * x ** 2
                out.update(x=x, f=f, f_se=f_se, fit=fit, mean=float(c[0]),
                           gain=float(c[1]), curve=float(c[2]),
                           t=float(tt.max()), even=bool(tt[1] > tt[0]),
                           swing=float(np.ptp(fit)))
            pairs.append(out)
    return dict(kind='random', modes=modes, pairs=pairs, time=time,
                fs=float(fs), measured=u is not None)


SURE = 4.0           # coefficient over its standard error, to be called sure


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
    if 'r' not in p:                     # a driven record: see _random
        return (np.isfinite(p['t']) and p['t'] >= SURE
                and p['swing'] >= SWING * fast['freq'])
    return p['r'] >= strong and p['swing'] >= SWING * fast['freq']


def _verdict(res):
    """One line for the page title: which pairs of modes are coupled."""
    modes = res['modes']
    c = [p for p in res['pairs'] if _coupled(p, modes[p['fast']])]
    if not c:
        return 'no pair of modes found coupled'
    return 'coupled: ' + ', '.join(
        f"{modes[p['fast']]['freq']:.4g} Hz with "
        f"{modes[p['slow']]['freq']:.4g} Hz" for p in c[:3]) \
        + (f' and {len(c) - 3} more' if len(c) > 3 else '')


def _describe_random(res):
    out = ['Frequency and damping against amplitude (a model fitted to the '
           'samples at each level; change for each doubling of amplitude):']
    for m in res['modes']:
        if not m['clear']:
            out.append(f"  {m['freq']:10.4g} Hz: not read (weak, heavily "
                       f"damped, or not found at every level)")
            continue
        sure = abs(m['slope']) >= 3 * m['slope_se'] \
            and abs(m['change']) >= 0.1
        word = 'hardening' if m['slope'] > 0 else 'softening'
        zmed = 100 * np.nanmedian(m['zeta'])
        zsure = (abs(m['z_slope']) >= 3 * m['z_slope_se']
                 and abs(m['z_slope']) >= max(0.02, 0.05 * abs(zmed)))
        out.append(
            f"  {m['freq']:10.4g} Hz: frequency {m['slope']:+.3f}% "
            f"(+/- {m['slope_se']:.3f}) per doubling, {m['change']:+.2f}% "
            f"over amplitude {m['a_range'][0]:.3g} to {m['a_range'][1]:.3g}"
            + (f' ({word})' if sure else ' (no clear trend)')
            + f"; damping {zmed:.2f}%, "
              f"{m['z_slope']:+.3f} (+/- {m['z_slope_se']:.3f}) per doubling"
            + (' (changes with amplitude)' if zsure else ''))
    done = [p for p in res['pairs'] if np.isfinite(p['t'])]
    if not done:
        out.append('Coupling: no fast and slow pair of modes to examine.')
        return out
    out.append('Coupling (a fast mode\'s frequency against a slow mode\'s '
               'motion at the same moment):')
    for p in sorted(done, key=lambda p: -p['t']):
        mf, ms = res['modes'][p['fast']], res['modes'][p['slow']]
        how = ('follows the size of the slow motion' if p['even']
               else 'follows the slow motion')
        out.append(
            f"  {mf['freq']:8.4g} Hz with {ms['freq']:.4g} Hz: swing "
            f"{p['swing']:.3g} Hz ({100 * p['swing'] / mf['freq']:.3f}%), "
            f"{p['t']:.1f} standard errors"
            + (f'  <- coupled, {how}' if _coupled(p, mf) else ''))
    return out


def describe_amplitude(res, strong=STRONG):
    """The findings as lines of text."""
    if res.get('kind') == 'random':
        return _describe_random(res)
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
    if res.get('kind') == 'random':
        return _plot_random(res, title, fig, dpi)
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
    a_g.set_xlabel('slow mode, Hz (click a cell to show that pair)')
    a_g.set_ylabel('fast mode, Hz')
    a_g.set_title('coupling: correlation of the fast mode\'s frequency\n'
                  'with the slow mode\'s motion (boxed: coupled)',
                  fontsize=10)
    fig.colorbar(im, ax=a_g, fraction=0.046, pad=0.03)

    # --- the most strongly coupled pair (a click on the grid picks another)
    done = [p for p in pairs if np.isfinite(p['r'])]
    p = max(done, key=lambda p: p['r']) if done else None
    _draw_decay_pair(a_s, a_t, modes, p, strong, chosen=False)
    _remember(fig, a_g, a_s, a_t)
    fig.suptitle((title + ': ' if title else '')
                 + 'frequency against amplitude, and coupling between modes'
                 + '\n' + _verdict(res), fontsize=11)
    fig.tight_layout()
    return fig


def _draw_decay_pair(a_s, a_t, modes, p, strong=STRONG, chosen=False):
    """The detail panels of a decay page for one pair (None: no pair)."""
    for a in (a_s, a_t):
        a.cla()
    if p is None or not np.isfinite(p.get('r', np.nan)):
        for a in (a_s, a_t):
            a.text(0.5, 0.5, 'no fast and slow pair of modes\nlong enough '
                   'to examine' if p is None else 'this pair could not be '
                   'examined:\ntoo short or too quiet', ha='center',
                   va='center', transform=a.transAxes, color='0.4')
            a.set_xticks([])
            a.set_yticks([])
        return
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
    a_s.set_title(f"{'chosen' if chosen else 'strongest'} pair: "
                  f"{mf['freq']:.4g} Hz with "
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


def _draw_random_pair(a_s, modes, p, chosen=False):
    """The detail panel of a driven record's page for one pair (None: no
    pair)."""
    a_s.cla()
    if p is None or not np.isfinite(p.get('t', np.nan)):
        a_s.text(0.5, 0.5, 'no fast and slow pair of modes\nto examine'
                 if p is None else 'this pair could not be read:\ntoo few '
                 'bins gave a pole', ha='center', va='center',
                 transform=a_s.transAxes, color='0.4')
        a_s.set_xticks([])
        a_s.set_yticks([])
        return
    mf, ms = modes[p['fast']], modes[p['slow']]
    a_s.errorbar(p['x'], p['f'] - p['mean'], p['f_se'], fmt='o', ms=4,
                 capsize=2, color='0.3', label='each bin of samples')
    xx = np.linspace(p['x'].min(), p['x'].max(), 100)
    a_s.plot(xx, p['gain'] * xx + p['curve'] * xx ** 2, 'r-', lw=1.4,
             label='line and parabola fitted')
    a_s.set_xlabel(f"signal of the {ms['freq']:.4g} Hz mode at the "
                   f"same moment")
    a_s.set_ylabel(f"{mf['freq']:.4g} Hz mode: frequency about its "
                   f"mean, Hz")
    a_s.set_title(f"{'chosen' if chosen else 'surest'} pair: "
                  f"{mf['freq']:.4g} Hz with "
                  f"{ms['freq']:.4g} Hz, {p['t']:.1f} standard errors"
                  + ('' if _coupled(p, mf) else ' (not coupled)'),
                  fontsize=10)
    a_s.legend(fontsize=8, loc='best')
    a_s.grid(alpha=0.3)


def _remember(fig, a_g, a_s, a_t):
    """Mark the panels a click on the coupling grid redraws (select_pair).
    Only the axes are kept on the figure, so a copy of it stays small."""
    fig._coupling_panels = (a_g, a_s, a_t)


def select_pair(fig, res, event=None, fast=None, slow=None):
    """Show the pair at a click on the coupling grid (event), or the pair
    of modes given by index (fast, slow), in the detail panels of a page
    from plot_amplitude, and box its cell in blue. Returns True if the
    page changed; the caller then redraws the canvas."""
    panels = getattr(fig, '_coupling_panels', None)
    if panels is None:
        return False
    a_g, a_s, a_t = panels
    if event is not None:
        if event.inaxes is not a_g or event.xdata is None:
            return False
        slow, fast = int(round(event.xdata)), int(round(event.ydata))
    p = next((q for q in res['pairs']
              if q['fast'] == fast and q['slow'] == slow), None)
    if p is None:                         # not a pair the grid holds
        return False
    for patch in list(a_g.patches):
        if patch.get_gid() == 'chosen pair':
            patch.remove()
    import matplotlib.pyplot as plt
    a_g.add_patch(plt.Rectangle((slow - 0.5, fast - 0.5), 1, 1, fill=False,
                                ec='tab:blue', lw=2.5, ls='--',
                                gid='chosen pair'))
    if res.get('kind') == 'random':
        _draw_random_pair(a_s, res['modes'], p, chosen=True)
    else:
        _draw_decay_pair(a_s, a_t, res['modes'], p, chosen=True)
    return True


def _plot_random(res, title='', fig=None, dpi=None):
    """The page for a record driven throughout (see _random)."""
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
    shown = [(m, c) for m, c in zip(modes, col) if m['clear']]

    for m, c in shown:
        a_f.errorbar(m['amp'], 100 * (m['f'] / m['quiet'] - 1),
                     100 * m['f_se'] / m['quiet'], fmt='.-', ms=5, lw=1.0,
                     capsize=2, color=c,
                     label=f"{m['freq']:.4g} Hz ({m['slope']:+.2f}% per "
                           f"doubling)")
        a_z.errorbar(m['amp'], 100 * m['zeta'], 100 * m['zeta_se'],
                     fmt='.-', ms=5, lw=1.0, capsize=2, color=c,
                     label=f"{m['freq']:.4g} Hz")
    a_f.set_xscale('log')
    a_f.axhline(0, color='0.6', lw=0.6)
    a_f.set_ylabel('frequency, % from its value at the lowest level')
    a_f.set_title('frequency against the mode\'s own amplitude (rising to '
                  'the right:\nhardening). A model fitted to the samples '
                  'at each level', fontsize=10)
    a_z.set_ylabel('damping, % of critical')
    a_z.set_xlabel('amplitude of the mode (units of the responses)')
    for a in (a_f, a_z):
        a.grid(alpha=0.3, which='both')
        if shown:
            a.legend(fontsize=7, loc='best')

    # --- the grid of coupling: swing, coloured by how sure it is
    n = len(modes)
    T = np.full((n, n), np.nan)
    for p in pairs:
        T[p['fast'], p['slow']] = p['t']
    im = a_g.imshow(np.ma.masked_invalid(T), vmin=0, vmax=10, cmap='YlOrRd',
                    origin='lower', aspect='auto')
    for p in pairs:
        if not np.isfinite(p['t']):
            continue
        mf = modes[p['fast']]
        a_g.text(p['slow'], p['fast'],
                 f"{100 * p['swing'] / mf['freq']:.2f}%", ha='center',
                 va='center', fontsize=8,
                 color='w' if p['t'] > 6 else 'k')
        if _coupled(p, mf):
            a_g.add_patch(plt.Rectangle((p['slow'] - 0.5, p['fast'] - 0.5),
                                        1, 1, fill=False, ec='k', lw=2))
    names = [f"{m['freq']:.4g}" for m in modes]
    a_g.set_xticks(range(n))
    a_g.set_xticklabels(names, rotation=60, fontsize=8)
    a_g.set_yticks(range(n))
    a_g.set_yticklabels(names, fontsize=8)
    a_g.set_xlabel('slow mode, Hz (click a cell to show that pair)')
    a_g.set_ylabel('fast mode, Hz')
    a_g.set_title('coupling: swing of the fast mode\'s frequency over the\n'
                  'slow mode\'s motion, % (colour: standard errors; boxed: '
                  'coupled)', fontsize=10)
    fig.colorbar(im, ax=a_g, fraction=0.046, pad=0.03)

    done = [p for p in pairs if np.isfinite(p['t'])]
    p = max(done, key=lambda p: p['t']) if done else None
    _draw_random_pair(a_s, modes, p, chosen=False)
    _remember(fig, a_g, a_s, None)

    # --- how the level wanders: each mode's amplitude along the record
    t = res['time']
    step = max(len(t) // 3000, 1)
    for m, c in shown:
        a_t.semilogy(t[::step], m['envelope'][::step], lw=0.8, color=c,
                     label=f"{m['freq']:.4g} Hz")
    a_t.set_xlabel('time, s')
    a_t.set_ylabel('amplitude of the mode')
    a_t.set_title('each mode\'s amplitude along the record (the range the '
                  'panels on the left are read over)', fontsize=10)
    a_t.grid(alpha=0.3, which='both')
    if shown:
        a_t.legend(fontsize=7, loc='best', ncol=2)
    fig.suptitle((title + ': ' if title else '')
                 + 'frequency and damping against amplitude, and coupling '
                 'between modes (record driven throughout'
                 + ('' if res.get('measured') else '; no input used') + ')'
                 + '\n' + _verdict(res), fontsize=11)
    fig.tight_layout()
    return fig
