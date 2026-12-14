"""
run_nn_inverse.py
=================
The inverse problem: given a target ACCELERATION waveform, find the drive
that produces it, using the network model (cva_inverse.solve_drive), and
check it by running the TRUE system with that drive.

For every case the target is the response of the true system to a hidden
drive at a level the network was not trained at, so a drive that produces
the target exactly is known to exist, and the solved drive can be compared
with the hidden one. Three drives are compared on the true system:

  FRF inverse      the linear inverse H+ Y from the training records
                   (the first drive of a TWR test)
  network          solve_drive: gradient descent on the drive through the
                   trained network, started from the FRF inverse, band-
                   limited to the trained band and force-limited to the
                   largest trained input
  TWR              classic drive correction on the true system,
                   u <- u + 0.7 H+ (target - response), started from each
                   of the two drives above. This shows how many runs of
                   the real system each start saves.
  network-corrected
                   the same loop with the network solving each correction
                   (cva_inverse.network_iterate), started from the network
                   drive: what to do when the system is too nonlinear for
                   a linear FRF correction.

Cases
-----
chain      Six-mass linear chain (cva_sim.simulate_chain, modes 100-806 Hz,
           force on mass 1, accelerations at all six masses; the same
           layout as r6dof). Trained at force levels 1, 3, 10. Target: the
           six accelerations for a hidden drive at level 5.
hardening  Duffing, hardening spring: x'' + 0.2 x' + x + x^3 = u. Trained
           at force rms 0.2, 0.5, 1.0. Targets: hidden drives at rms 0.5
           (moderately nonlinear) and 0.75 (strongly nonlinear).
r6dof      The r6dof linear records. The network is trained on the first
           40 s of both records; the target is the measured response over
           the last 20 s of the 5x record. There is no simulator for r6dof,
           so the check is the solved drive against the measured drive
           that actually produced the target (and the network's own free
           run). Skipped when the data are not found (set CVAPY_R6DOF).

Training records carry 1% measurement noise on input and response, as in
run_nn_replicate.py; targets are noise free.

    python run_nn_inverse.py                     # every case, then plots
    python run_nn_inverse.py chain hardening     # some cases, then plots
    python run_nn_inverse.py plot                # plots from saved runs
    python run_nn_inverse.py --quick chain       # short training, smoke test

Writes to results/nn_inverse/ (results/nn_inverse_quick/ with --quick):
    inverse_time.png    target and true-system response to the solved drive
    inverse_drive.png   solved drive against the hidden drive
    twr.png             error against number of true-system runs (TWR)
    tables.txt          error metrics
"""
import io
import sys
import time
from pathlib import Path

import numpy as np

import run_nn_replicate as rep

OUT = Path(__file__).parent / 'results' / 'nn_inverse'
QUICK = False
TWR_ITERS = 4
CHAIN_FS = 2500.0
CHAIN_TARGET_LEVEL, CHAIN_TARGET_DUR = 5.0, 2.0
HARD_TARGETS, HARD_TARGET_DUR = [0.5, 0.75], 400.0
NET_ITERS = 2
SOLVE = dict(chain=dict(window=300, iters=200, optimizer='lbfgs'),
             hardening=dict(window=150, iters=1000, optimizer='lbfgs'),
             r6dof=dict(window=300, iters=200, optimizer='lbfgs'))


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def taper(n, ramp):
    """Ones, with a half-cosine rise over the first `ramp` samples and fall
    over the last `ramp`, so a drive starts and ends at rest."""
    w = np.ones(n)
    r = 0.5 * (1 - np.cos(np.pi * np.arange(ramp) / ramp))
    w[:ramp] = r
    w[n - ramp:] = r[::-1]
    return w


def drive_err_band(u_true, u, target, fs, skip=0, floor_db=30.0):
    """Drive nrmse counted only over the frequencies where the target
    response is within floor_db of its peak PSD: where the drive actually
    moves the response. Outside them (below the first mode of the Duffing,
    above the last mode of the chain) the drive is barely determined by
    the response, and any drive there is as good as any other."""
    from scipy.signal import welch
    a = np.asarray(u_true, float).reshape(len(u_true), -1)[skip:, 0]
    b = np.asarray(u, float).reshape(len(u), -1)[skip:, 0]
    y = np.asarray(target, float).reshape(len(target), -1)[skip:]
    nper = int(2 ** np.floor(np.log2(max(len(a) // 8, 16))))
    f, Py = welch(y, fs, nperseg=nper, axis=0)
    Py = Py.sum(1)
    _, Pe = welch(b - a, fs, nperseg=nper)
    _, Pa = welch(a, fs, nperseg=nper)
    inb = Py > Py.max() * 10 ** (-floor_db / 10)
    return float(np.sqrt(Pe[inb].sum() / Pa[inb].sum()))


def nrmse(a, p, skip=0):
    a = np.asarray(a, float).reshape(len(a), -1)[skip:]
    p = np.asarray(p, float).reshape(len(p), -1)[skip:]
    return np.sqrt(((p - a) ** 2).mean(0)) / a.std(0)


def prepare(kind, train, fs):
    """Train the network on the training records; the FRF, band and force
    limit from the same records."""
    from cva_inverse import input_band, narx_frf
    from cva_replicate import fit_levels
    kw = rep.fit_kw(rep.DUF_FIT if kind == 'hardening' else rep.CHAIN_FIT)
    log(f'{kind}: training the network')
    t0 = time.time()
    net = fit_levels(train, fs, **kw)
    log(f'{kind}: network trained in {time.time() - t0:.0f} s')
    # the FRF used by the linear inverse and by TWR: the linear model of
    # the same form fitted to the same records (a parametric FRF; an H1
    # estimate cannot resolve the lightly damped chain modes)
    lin = fit_levels(train, fs, lags=kw['lags'], hidden=0)
    return dict(kind=kind, net=net, H=lambda f: narx_frf(lin, f),
                band=input_band(train, fs),
                u_lim=max(np.abs(np.asarray(u)).max() for u, _ in train))


def solve_case(name, prep, fs, target, system, u_true, settle):
    """Solve for the drive, check it on the true system, run TWR from the
    FRF drive and from the network drive; save the case."""
    from cva_inverse import (frf_drive, network_iterate, solve_drive,
                             twr_iterate)
    H, band, u_lim = prep['H'], prep['band'], prep['u_lim']
    u_frf = frf_drive(H, None, fs, target, band=band)
    sk = dict(SOLVE[prep['kind']])
    if QUICK:
        sk['iters'] = 30
    log(f'{name}: solving for the drive through the network '
        f'({sk["iters"]} iterations)')
    sol = solve_drive(prep['net'], target, u_init=u_frf, band=band, fs=fs,
                      u_limit=u_lim, verbose=True, **sk)
    log(f'{name}: solved in {sol.seconds:.0f} s')

    save = dict(name=name, fs=fs, settle=settle, target=target,
                u_frf=u_frf, u_net=sol.u, pred_net=sol.pred,
                loss=np.array(sol.history), u_limit=u_lim,
                band=np.array(band))
    if u_true is not None:
        save['u_true'] = u_true
    if system is not None:
        log(f'{name}: running the true system with each drive')
        save['true_frf'] = system(u_frf)
        save['true_net'] = system(sol.u)
        for tag, u0 in (('frf', u_frf), ('net', sol.u)):
            log(f'{name}: TWR on the true system from the {tag} drive')
            h = twr_iterate(system, H, None, fs, target, u0=u0,
                            iters=TWR_ITERS, band=band, skip=settle,
                            u_limit=u_lim, verbose=True)
            save[f'twr_{tag}'] = h.nrmse
        log(f'{name}: drive iteration on the true system, corrected '
            f'through the network')
        # each correction starts from the last drive, so needs fewer steps
        ck = dict(sk, iters=max(sk['iters'] // 3, 10))
        h = network_iterate(system, prep['net'], target, sol.u,
                            runs=1 if QUICK else NET_ITERS, skip=settle,
                            band=band, fs=fs, u_limit=u_lim, **ck)
        for k, v in enumerate(h.nrmse.mean(1)):
            log(f'{name}: network-corrected run {k}: nrmse {v:.2%}')
        save['twr_nn'] = h.nrmse
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / f'case_{name}.npz', **save)


# -- linear chain ---------------------------------------------------------------
def chain_system(u):
    from cva_sim import simulate_chain
    return simulate_chain(force=np.asarray(u).ravel(), fs=CHAIN_FS).datout


def case_chain():
    from cva_sim import simulate_chain
    log('chain: simulating training records')
    rng = np.random.default_rng(1)
    dur = 2.0 if QUICK else 8.0
    train = []
    for i, L in enumerate(rep.CHAIN_TRAIN):
        r = simulate_chain(duration=dur, seed=10 + i)
        train.append((rep.noisy(L * r.inputd, rng),
                      rep.noisy(L * r.datout, rng)))
    n = int(CHAIN_TARGET_DUR * CHAIN_FS)
    u_true = (CHAIN_TARGET_LEVEL * np.random.default_rng(200)
              .standard_normal(n) * taper(n, 250))[:, None]
    target = chain_system(u_true)
    prep = prepare('chain', train, CHAIN_FS)
    solve_case('chain', prep, CHAIN_FS, target, chain_system, u_true,
               settle=int(0.1 * CHAIN_FS))


# -- hardening Duffing ----------------------------------------------------------------
def duffing_system(u5):
    """The true hardening Duffing, started at rest, driven by a 5 Hz drive
    (interpolated to 20 Hz to integrate); acceleration at 5 Hz."""
    from scipy.signal import decimate, resample_poly
    from cva_sim import simulate_duffing
    u5 = np.asarray(u5, float).ravel()
    u20 = resample_poly(u5, rep.DUF_DECIM, 1)
    r = simulate_duffing(force=u20, fs=rep.DUF_FS, x0=(0.0, 0.0), skip=0.0,
                         **rep.HARDENING)
    a = decimate(r.accel[:, 0], rep.DUF_DECIM, ftype='fir')
    return a[:len(u5), None]


def case_hardening():
    from scipy.signal import decimate
    from cva_sim import duffing_force
    c = rep.DUFFING['hardening']
    fs = rep.DUF_FS / rep.DUF_DECIM
    rng = np.random.default_rng(2)
    dur = 500.0 if QUICK else rep.DUF_TRAIN_DUR
    log('hardening: simulating training records')
    train = []
    for i, s in enumerate(c['train']):
        u, a, _ = rep.duffing_record(c['kw'], s, 10 + i, dur)
        train.append((rep.noisy(u, rng), rep.noisy(a, rng)))
    prep = prepare('hardening', train, fs)
    for j, s in enumerate(HARD_TARGETS):
        n20 = int(HARD_TARGET_DUR * rep.DUF_FS)
        u20 = duffing_force(HARD_TARGET_DUR, rep.DUF_FS, s, rep.DUF_BAND,
                            seed=300 + j) * taper(n20, int(20 * rep.DUF_FS))
        u_true = decimate(u20, rep.DUF_DECIM, ftype='fir')[:, None]
        target = duffing_system(u_true)
        solve_case(f'hardening_{s:g}', prep, fs, target, duffing_system,
                   u_true, settle=int(40 * fs))


# -- r6dof ---------------------------------------------------------------------------
def case_r6dof():
    from run_r6dof_spectra import FS, RECORDS
    d = rep.r6dof_dir()
    files = [RECORDS['linear'], RECORDS['linear, 5x level']]
    if not all((d / f).exists() for f in files):
        log(f'r6dof: data not found in {d}, skipped')
        return
    log('r6dof: loading')
    recs = []
    for f in files:
        a = np.loadtxt(d / f)
        recs.append((a[:, 6:7], a[:, :6]))
    n = int(rep.R6_SPLIT * FS)
    if QUICK:
        recs = [(u[:int(12 * FS)], y[:int(12 * FS)]) for u, y in recs]
        n = int(8 * FS)
    train = [(u[:n], y[:n]) for u, y in recs]
    u_true, target = recs[1][0][n:], recs[1][1][n:]
    prep = prepare('r6dof', train, FS)
    solve_case('r6dof', prep, FS, target, None, u_true,
               settle=int(0.1 * FS))


# -- tables and plots -----------------------------------------------------------
NAMES = ['chain', 'hardening_0.5', 'hardening_0.75', 'r6dof']
TITLES = {'chain': 'six-mass linear chain, level 5 (trained 1, 3, 10)',
          'hardening_0.5': 'hardening Duffing, force rms 0.5 '
                           '(trained 0.2, 0.5, 1.0)',
          'hardening_0.75': 'hardening Duffing, force rms 0.75 '
                           '(trained 0.2, 0.5, 1.0)',
          'r6dof': 'r6dof linear, 5x level, last 20 s (measured)'}


def load_case(name):
    f = OUT / f'case_{name}.npz'
    if not f.exists():
        return None
    z = np.load(f, allow_pickle=False)
    d = {k: z[k] for k in z.files}
    d['fs'], d['settle'] = float(d['fs']), int(d['settle'])
    return d


def tables(cases):
    buf = io.StringIO()
    p = lambda *a: print(*a, file=buf)   # noqa: E731
    p('Solving for the drive that produces a target acceleration waveform.')
    p('nrmse: rms error / rms target, mean over channels (0 exact).')
    p('Response error is measured on the TRUE system run with the drive, '
      'except where noted.')
    p('Drive error: the solved drive against the hidden drive that made '
      'the target.\n')
    for name, d in cases.items():
        sk = d['settle']
        p('=' * 78)
        p(TITLES.get(name, name))
        p(f"  {'':34s}{'response':>10s}{'drive':>10s}{'in band':>10s}")
        rows = [('FRF inverse (linear)', 'true_frf', 'u_frf'),
                ('network solve, true system', 'true_net', 'u_net'),
                ('network solve, network run', 'pred_net', None)]
        for lab, rk, uk in rows:
            if rk not in d:
                continue
            r = nrmse(d['target'], d[rk], sk).mean()
            if uk and 'u_true' in d:
                dr = f"{nrmse(d['u_true'], d[uk], sk).mean():10.2%}"
                db = f"{drive_err_band(d['u_true'], d[uk], d['target'], d['fs'], sk):10.2%}"
            else:
                dr = db = f"{'':10s}"
            p(f'  {lab:34s}{r:10.2%}{dr}{db}')
        if 'u_true' in d and 'true_net' not in d:
            for lab, uk in (('FRF inverse (linear)', 'u_frf'),
                            ('network solve', 'u_net')):
                db = drive_err_band(d['u_true'], d[uk], d['target'],
                                    d['fs'], sk)
                p(f"  {lab + ', drive only':34s}{'':>10s}"
                  f"{nrmse(d['u_true'], d[uk], sk).mean():10.2%}"
                  f"{db:10.2%}")
        if 'twr_frf' in d:
            p('  TWR on the true system, nrmse after each run '
              '(run 0 = the starting drive):')
            for tag, lab in (('frf', 'from FRF inverse'),
                             ('net', 'from network drive'),
                             ('nn', 'network corrections')):
                if f'twr_{tag}' not in d:
                    continue
                p(f'    {lab:22s}' + ' '.join(
                    f'{v:7.2%}' for v in d[f'twr_{tag}'].mean(1)))
        if d['target'].shape[1] > 1 and 'true_net' in d:
            e = nrmse(d['target'], d['true_net'], sk)
            p('  network solve, true system, per channel: '
              + ' '.join(f'{v:.2%}' for v in e))
        p('')
    return buf.getvalue()


def _window(d, span):
    fs, sk = d['fs'], d['settle']
    n = len(d['target'])
    i0 = sk + int(0.3 * (n - sk))
    return slice(i0, min(i0 + int(span * fs), n))


def _span(d):
    return 0.04 if d['fs'] > 100 else 100.0


def plot_time(cases, path):
    import matplotlib.pyplot as plt
    names = list(cases)
    fig, axs = plt.subplots(len(names), 1, figsize=(12, 2.6 * len(names)
                                                    + 0.8), squeeze=False)
    for ax, name in zip(axs[:, 0], names):
        d = cases[name]
        ch = d['target'].shape[1] - 1
        sl = _window(d, _span(d))
        t = np.arange(sl.start, sl.stop) / d['fs']
        ax.plot(t, d['target'][sl, ch], 'k', lw=1.3, label='target')
        if 'true_frf' in d:
            ax.plot(t, d['true_frf'][sl, ch], color='tab:orange', lw=0.9,
                    label='true system, FRF-inverse drive')
        key = 'true_net' if 'true_net' in d else 'pred_net'
        lab = ('true system, network drive' if key == 'true_net'
               else 'network run, network drive')
        ax.plot(t, d[key][sl, ch], color='tab:red', lw=1.0, ls='--',
                label=lab)
        e_net = nrmse(d['target'], d[key], d['settle']).mean()
        txt = f'network drive {e_net:.1%}'
        if 'true_frf' in d:
            e_frf = nrmse(d['target'], d['true_frf'], d['settle']).mean()
            txt = f'FRF drive {e_frf:.1%},  ' + txt
        chn = f', mass {ch + 1}' if d['target'].shape[1] > 1 else ''
        ax.set_title(f'{TITLES.get(name, name)}{chn}    response nrmse: '
                     f'{txt}', fontsize=9.5, loc='left')
        ax.set_ylabel('accel.')
        ax.grid(True, alpha=0.3)
        ax.legend(loc='upper right', fontsize=7.5, ncol=3)
    axs[-1, 0].set_xlabel('time, s')
    fig.suptitle('Target acceleration and the response to the solved drive',
                 fontsize=11.5)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.35 / fig.get_figheight()))
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_drive(cases, path):
    import matplotlib.pyplot as plt
    names = [n for n in cases if 'u_true' in cases[n]]
    fig, axs = plt.subplots(len(names), 1, figsize=(12, 2.4 * len(names)
                                                    + 0.8), squeeze=False)
    for ax, name in zip(axs[:, 0], names):
        d = cases[name]
        sl = _window(d, _span(d))
        t = np.arange(sl.start, sl.stop) / d['fs']
        ax.plot(t, d['u_true'][sl, 0], 'k', lw=1.3,
                label='hidden drive (made the target)')
        ax.plot(t, d['u_frf'][sl, 0], color='tab:orange', lw=0.9,
                label='FRF inverse')
        ax.plot(t, d['u_net'][sl, 0], color='tab:red', lw=1.0, ls='--',
                label='network solve')
        ef = drive_err_band(d['u_true'], d['u_frf'], d['target'], d['fs'],
                            d['settle'])
        en = drive_err_band(d['u_true'], d['u_net'], d['target'], d['fs'],
                            d['settle'])
        ax.set_title(f'{TITLES.get(name, name)}    drive nrmse in the '
                     f'response band: FRF {ef:.1%},  network {en:.1%}',
                     fontsize=9.5, loc='left')
        ax.set_ylabel('force')
        ax.grid(True, alpha=0.3)
        ax.legend(loc='upper right', fontsize=7.5, ncol=3)
    axs[-1, 0].set_xlabel('time, s')
    fig.suptitle('Solved drive against the drive that made the target',
                 fontsize=11.5)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.35 / fig.get_figheight()))
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_twr(cases, path):
    import matplotlib.pyplot as plt
    names = [n for n in cases if 'twr_frf' in cases[n]]
    if not names:
        return
    fig, axs = plt.subplots(1, len(names), figsize=(4.6 * len(names), 4.2),
                            squeeze=False)
    for ax, name in zip(axs[0], names):
        d = cases[name]
        k = np.arange(len(d['twr_frf']))
        ax.semilogy(k, d['twr_frf'].mean(1), 'o-', color='tab:orange',
                    label='TWR from FRF inverse')
        ax.semilogy(k, d['twr_net'].mean(1), 's-', color='tab:red',
                    label='TWR from network drive')
        if 'twr_nn' in d:
            kn = np.arange(len(d['twr_nn']))
            ax.semilogy(kn, d['twr_nn'].mean(1), 'd-', color='tab:purple',
                        label='network drive, network corrections')
        ax.set_xticks(k)
        ax.set_xlabel('runs of the true system')
        ax.set_title(TITLES.get(name, name), fontsize=9)
        ax.grid(True, which='both', alpha=0.3)
    axs[0, 0].set_ylabel('response nrmse')
    axs[0, 0].legend(fontsize=8)
    fig.suptitle('Drive iteration on the true system: error after each run',
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plots():
    import cva_plotting
    cva_plotting.set_show(False)
    cases = {n: d for n in NAMES if (d := load_case(n)) is not None}
    if not cases:
        log('nothing to plot yet')
        return
    text = tables(cases)
    (OUT / 'tables.txt').write_text(text, encoding='utf-8')
    print(text)
    plot_time(cases, OUT / 'inverse_time.png')
    plot_drive(cases, OUT / 'inverse_drive.png')
    plot_twr(cases, OUT / 'twr.png')
    log(f'written to {OUT}/')


CASES = dict(chain=case_chain, hardening=case_hardening, r6dof=case_r6dof)


def main(args=None):
    global QUICK, OUT
    args = list(sys.argv[1:] if args is None else args)
    if '--quick' in args:
        QUICK = True
        rep.QUICK = True
        OUT = OUT.parent / 'nn_inverse_quick'
        args.remove('--quick')
    todo = args or list(CASES) + ['plot']
    for a in todo:
        if a == 'plot':
            continue
        if a not in CASES:
            raise SystemExit(f'unknown case {a!r}; choose from '
                             f'{", ".join(CASES)} or plot')
        log(f'{a}: started')
        CASES[a]()
        log(f'{a}: done')
    plots()


if __name__ == '__main__':
    main()
