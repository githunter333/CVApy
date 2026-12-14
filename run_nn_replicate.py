"""
run_nn_replicate.py
===================
How well does a neural network model, trained on random-excitation records
at several levels, reproduce the ACCELERATION response to a new random
input? Every prediction is a free run (simulation): the model sees only the
measured input and its own past predictions after the first few samples.

Cases
-----
chain      Six-mass linear chain (cva_sim.simulate_chain, modes 100-806 Hz,
           force on mass 1, accelerations at all six masses). Trained at
           force levels 1, 3 and 10; tested on new inputs at levels 2 and 5.
r6dof      The two r6dof linear records (1x and 5x level). Trained on the
           first 40 s of both, tested on the last 20 s of each, a stretch
           of input the model has not seen. Skipped when the data folder is
           not found (set CVAPY_R6DOF to the folder to point at it).
hardening  Duffing, hardening spring: x'' + 0.2 x' + x + x^3 = u.
           Trained at force rms 0.2, 0.5 and 1.0; tested at 0.35 and 0.75
           (inside the trained range) and at 1.5 (above it).
onewell    Duffing, double well (x'' + 0.1 x' - x + x^3 = u) forced
           gently, so it stays in one well: a lopsided (quadratic plus
           cubic) spring. Trained at 0.03, 0.05, 0.07; tested at 0.06.
chaotic    The same double well forced hard enough to cross between the
           wells: conditional Lyapunov exponent > 0. Trained at 0.3, 0.6,
           1.0; tested at 0.8. Only the statistics can match here. As a
           yardstick, the true system is also run again on the same input
           from a starting state 1e-4 away (the "replica"): it loses the
           waveform just as the model does.

The Duffing force is random, band-limited to 0.5 Hz, and the records are
decimated to 5 Hz (about 30 samples per natural period). All records,
training and test, have 1% measurement noise on input and response.

    python run_nn_replicate.py                      # every case, then plots
    python run_nn_replicate.py chain hardening      # some cases, then plots
    python run_nn_replicate.py plot                 # plots from saved runs
    python run_nn_replicate.py --quick chain        # short training, a smoke test

(--quick writes to results/nn_replicate_quick/ instead.)
Each case saves results/nn_replicate/case_<name>.npz, so cases can be run
in separate processes at the same time and plotted together afterwards.

Writes to results/nn_replicate/:
    linear_time.png     actual and predicted acceleration, linear systems
    linear_psd.png      their PSDs
    duffing_time.png    actual and predicted acceleration, each Duffing test
    duffing_psd.png     their PSDs
    error_growth.png    running error along each test record
    tables.txt          error metrics, network against the linear model
"""
import io
import os
import sys
import time
from pathlib import Path

import numpy as np

OUT = Path(__file__).parent / 'results' / 'nn_replicate'
NOISE = 0.01
QUICK = False

# -- the cases ---------------------------------------------------------------
HARDENING = dict(alpha=1.0, beta=1.0, delta=0.2)
DOUBLE_WELL = dict(alpha=-1.0, beta=1.0, delta=0.1)
DUFFING = {
    'hardening': dict(kw=HARDENING, train=[0.2, 0.5, 1.0],
                      test=[0.35, 0.75, 1.5], test_dur=400.0),
    'onewell':   dict(kw=DOUBLE_WELL, train=[0.03, 0.05, 0.07],
                      test=[0.06], test_dur=400.0),
    'chaotic':   dict(kw=DOUBLE_WELL, train=[0.3, 0.6, 1.0],
                      test=[0.8], test_dur=2000.0),
}
DUF_FS, DUF_DECIM, DUF_BAND = 20.0, 4, 0.5     # simulate at 20 Hz, keep 5 Hz
DUF_TRAIN_DUR = 2200.0
DUF_FIT = dict(lags=12, hidden=256, epochs=200, steps=10, tune_epochs=40)
CHAIN_FIT = dict(lags=8, hidden=128, epochs=60, steps=10, tune_epochs=15)
CHAIN_TRAIN, CHAIN_TEST = [1.0, 3.0, 10.0], [2.0, 5.0]
R6_SPLIT = 40.0                                  # s of each record to train on


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def noisy(x, rng):
    x = np.asarray(x, float)
    return x + NOISE * x.std(0) * rng.standard_normal(x.shape)


def fit_kw(base):
    kw = dict(base)
    if QUICK:
        kw.update(epochs=8, tune_epochs=4, hidden=min(kw['hidden'], 32))
    return kw


def fit_both(records, fs, base):
    """The network and the linear model of the same form."""
    from cva_replicate import fit_levels
    kw = fit_kw(base)
    t0 = time.time()
    net = fit_levels(records, fs, **kw)
    log(f"  network trained in {time.time() - t0:.0f} s")
    lin = fit_levels(records, fs, lags=kw['lags'], hidden=0)
    return net, lin


def run_tests(name, net, lin, tests, fs, extra=None):
    """Free-run both models on each test record and save everything."""
    from cva_replicate import free_run_record
    save = dict(fs=fs, name=name, labels=[], reach=net.reach)
    for i, (label, u, y) in enumerate(tests):
        t0 = time.time()
        save[f'u{i}'] = u
        save[f'a{i}'] = y
        save[f'p{i}'] = free_run_record(net, u, y)
        save[f'l{i}'] = free_run_record(lin, u, y)
        save['labels'].append(label)
        log(f"  free run, {label}: {time.time() - t0:.0f} s")
    for k, v in (extra or {}).items():
        save[k] = v
    save['labels'] = np.array(save['labels'])
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / f'case_{name}.npz', **save)


# -- linear chain -------------------------------------------------------------
def case_chain():
    from cva_sim import simulate_chain
    log('chain: simulating')
    rng = np.random.default_rng(1)
    dur = 2.0 if QUICK else 8.0
    train = []
    for i, L in enumerate(CHAIN_TRAIN):
        r = simulate_chain(duration=dur, seed=10 + i)
        train.append((noisy(L * r.inputd, rng), noisy(L * r.datout, rng)))
    tests = []
    for i, L in enumerate(CHAIN_TEST):
        r = simulate_chain(duration=2.0, seed=100 + i)
        tests.append((f'level {L:g} (trained 1, 3, 10)',
                      noisy(L * r.inputd, rng), noisy(L * r.datout, rng)))
    log('chain: training')
    net, lin = fit_both(train, 2500.0, CHAIN_FIT)
    run_tests('chain', net, lin, tests, 2500.0)


# -- r6dof linear records ------------------------------------------------------
def r6dof_dir():
    import run_r6dof_spectra
    return Path(os.environ.get('CVAPY_R6DOF', run_r6dof_spectra.DATA))


def case_r6dof():
    from run_r6dof_spectra import FS, RECORDS
    d = r6dof_dir()
    files = [RECORDS['linear'], RECORDS['linear, 5x level']]
    if not all((d / f).exists() for f in files):
        log(f'r6dof: data not found in {d}, skipped')
        return
    log('r6dof: loading')
    recs = []
    for f in files:
        a = np.loadtxt(d / f)
        recs.append((a[:, 6:7], a[:, :6]))
    n = int(R6_SPLIT * FS)
    if QUICK:
        recs = [(u[:int(12 * FS)], y[:int(12 * FS)]) for u, y in recs]
        n = int(8 * FS)
    train = [(u[:n], y[:n]) for u, y in recs]
    tests = [(lab, u[n:], y[n:]) for lab, (u, y) in
             zip(['1x level, last 20 s', '5x level, last 20 s'], recs)]
    log('r6dof: training')
    net, lin = fit_both(train, FS, CHAIN_FIT)
    run_tests('r6dof', net, lin, tests, FS)


# -- Duffing -------------------------------------------------------------------
def duffing_record(kw, sigma, seed, duration, x0=(1.0, 0.0)):
    """Force and acceleration, decimated to 5 Hz, without noise, and the
    true conditional Lyapunov exponent."""
    from scipy.signal import decimate
    from cva_sim import simulate_duffing
    r = simulate_duffing(duration=duration, fs=DUF_FS, sigma=sigma,
                         band=DUF_BAND, seed=seed, x0=x0, **kw)
    u = decimate(r.inputd[:, 0], DUF_DECIM, ftype='fir')
    a = decimate(r.accel[:, 0], DUF_DECIM, ftype='fir')
    return u[50:-50, None], a[50:-50, None], r.lyap


def case_duffing(name):
    c = DUFFING[name]
    fs = DUF_FS / DUF_DECIM
    rng = np.random.default_rng(2)
    dur = 500.0 if QUICK else DUF_TRAIN_DUR
    log(f'{name}: simulating')
    train, lam_train = [], []
    for i, s in enumerate(c['train']):
        u, a, lam = duffing_record(c['kw'], s, 10 + i, dur)
        train.append((noisy(u, rng), noisy(a, rng)))
        lam_train.append(lam)
    tests, lam_test, replicas = [], [], []
    rng_t = np.random.default_rng(3)
    for i, s in enumerate(c['test']):
        u, a, lam = duffing_record(c['kw'], s, 100 + i, c['test_dur'])
        inside = c['train'][0] <= s <= c['train'][-1]
        tests.append((f"force rms {s:g} ({'inside' if inside else 'ABOVE'}"
                      f" trained {', '.join(f'{v:g}' for v in c['train'])})",
                      noisy(u, rng_t), noisy(a, rng_t)))
        lam_test.append(lam)
        # the true system again, same force, started 1e-4 away
        _, a2, _ = duffing_record(c['kw'], s, 100 + i, c['test_dur'],
                                  x0=(1.0 + 1e-4, 0.0))
        replicas.append(noisy(a2, rng_t))
    log(f'{name}: training')
    net, lin = fit_both(train, fs, DUF_FIT)
    extra = dict(lam_train=np.array(lam_train), lam_test=np.array(lam_test))
    for i, r in enumerate(replicas):
        extra[f'r{i}'] = r
    run_tests(name, net, lin, tests, fs, extra)


# -- plots and tables -----------------------------------------------------------
def load_case(name):
    f = OUT / f'case_{name}.npz'
    if not f.exists():
        return None
    z = np.load(f, allow_pickle=False)
    d = {k: z[k] for k in z.files}
    d['fs'] = float(d['fs'])
    d['reach'] = int(d['reach'])
    return d


def settle(d):
    """Samples left out at the start: the start-up of the free run. Long
    enough for the start-up transient of each system to die away."""
    return max(d['reach'], int(round((0.02 if d['fs'] > 100 else 40.0)
                                     * d['fs'])))


def tables(cases):
    from cva_replicate import Comparison, compare
    buf = io.StringIO()
    p = lambda *a: print(*a, file=buf)   # noqa: E731
    p('Free-run (simulation) prediction of the acceleration response to a '
      'new random input.')
    p('nrmse: rms error / rms actual (0 exact; about 1.4 for two unrelated '
      'signals of the same rms).')
    p('PSD dB: mean |predicted/actual| PSD ratio over the band within 30 dB '
      'of the peak.')
    p(f'Measurement noise {NOISE:.0%} on every record, so nrmse cannot go '
      f'much below {NOISE:.0%}.\n')
    for name, d in cases.items():
        p('=' * 78)
        p(name.upper())
        if 'lam_test' in d:
            p('true conditional Lyapunov exponent, 1/s: training '
              + ', '.join(f'{v:+.3f}' for v in d['lam_train'])
              + '; test ' + ', '.join(f'{v:+.3f}' for v in d['lam_test']))
        sk = settle(d)
        for i, lab in enumerate(d['labels']):
            p(f'\n  test: {lab}')
            p(f"    {'':22s}{Comparison.HEADER}")
            rows = [('network', d[f'p{i}']), ('linear model', d[f'l{i}'])]
            if f'r{i}' in d:
                rows.append(('true system, replica', d[f'r{i}']))
            for who, pred in rows:
                c = compare(d[f'a{i}'], pred, d['fs'], skip=sk)
                p(f'    {who:22s}{c.row()}')
            n_ch = d[f'a{i}'].shape[1]
            if n_ch > 1:
                c = compare(d[f'a{i}'], d[f'p{i}'], d['fs'], skip=sk)
                for k in range(n_ch):
                    p(f"    {'  network, mass ' + str(k + 1):22s}{c.row(k)}")
        p('')
    return buf.getvalue()


def plot_time_rows(rows, title, path, span):
    """One row per (case, test): actual and predicted over `span` seconds."""
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(len(rows), 1, figsize=(12, 2.3 * len(rows) + 0.8),
                            squeeze=False)
    for ax, (lab, d, i, ch) in zip(axs[:, 0], rows):
        fs = d['fs']
        a, pr = d[f'a{i}'][:, ch], d[f'p{i}'][:, ch]
        i0 = settle(d) + int(0.25 * (len(a) - settle(d)))
        sl = slice(i0, min(i0 + int(span * fs), len(a)))
        t = np.arange(sl.start, sl.stop) / fs
        ax.plot(t, a[sl], color='k', lw=1.1, label='actual')
        ax.plot(t, pr[sl], color='tab:red', lw=0.9, ls='--',
                label='network, free run')
        ax.plot(t, pr[sl] - a[sl], color='tab:blue', lw=0.7, alpha=0.8,
                label='error (predicted - actual)')
        from cva_replicate import compare
        c = compare(d[f'a{i}'][:, ch], pr, fs, skip=settle(d))
        ax.set_title(f'{lab}    nrmse {c.nrmse[0]:.1%},  rms ratio '
                     f'{c.rms_ratio[0]:.2f},  PSD error {c.psd_db[0]:.1f} dB',
                     fontsize=9.5, loc='left')
        ax.set_ylabel('accel.')
        ax.grid(True, alpha=0.3)
    axs[0, 0].legend(loc='upper right', fontsize=8, ncol=3)
    axs[-1, 0].set_xlabel('time, s')
    fig.suptitle(title, fontsize=11.5)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.35 / fig.get_figheight()))
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_psd_rows(rows, title, path, ncol=2):
    import matplotlib.pyplot as plt
    from cva_replicate import compare
    nr = int(np.ceil(len(rows) / ncol))
    fig, axs = plt.subplots(nr, ncol, figsize=(6 * ncol, 3.2 * nr + 0.6),
                            squeeze=False)
    for ax in axs.ravel()[len(rows):]:
        ax.set_visible(False)
    for ax, (lab, d, i, ch) in zip(axs.ravel(), rows):
        a = d[f'a{i}'][:, ch]
        c = compare(a, d[f'p{i}'][:, ch], d['fs'], skip=settle(d))
        ax.semilogy(c.f, c.psd_act[:, 0], 'k', lw=1.2, label='actual')
        ax.semilogy(c.f, c.psd_pred[:, 0], color='tab:red', lw=1.0, ls='--',
                    label='network, free run')
        if f'r{i}' in d:
            cr = compare(a, d[f'r{i}'][:, ch], d['fs'], skip=settle(d))
            ax.semilogy(cr.f, cr.psd_pred[:, 0], color='tab:green', lw=0.8,
                        alpha=0.8, label='true system, replica')
        top = c.psd_act[:, 0].max()
        ax.set_ylim(top * 1e-5, top * 5)
        ax.set_title(f'{lab}\nPSD error {c.psd_db[0]:.1f} dB', fontsize=9)
        ax.set_xlabel('Hz')
        ax.grid(True, which='both', alpha=0.25)
    axs[0, 0].legend(fontsize=8)
    fig.suptitle(title, fontsize=11.5)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.35 / fig.get_figheight()))
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_error_growth(cases, path):
    import matplotlib.pyplot as plt
    from cva_replicate import error_growth
    fig, ax = plt.subplots(figsize=(13, 5.5))
    for name, d in cases.items():
        for i, lab in enumerate(d['labels']):
            t, e = error_growth(d[f'a{i}'], d[f'p{i}'], d['fs'],
                                skip=settle(d))
            ax.semilogy(t / t[-1], e, lw=1.2, label=f'{name}: {lab}')
        if 'r0' in d and d['lam_test'][0] > 0:     # chaotic only
            t, e = error_growth(d['a0'], d['r0'], d['fs'], skip=settle(d))
            ax.semilogy(t / t[-1], e, 'k:', lw=1.2,
                        label=f'{name}: true system, replica')
    ax.axhline(np.sqrt(2), color='0.4', lw=0.8, ls='--')
    ax.text(0.01, np.sqrt(2) * 1.08, 'unrelated signals', fontsize=8,
            color='0.3')
    ax.set_xlabel('fraction of the test record')
    ax.set_ylabel('running rms error / rms actual')
    ax.set_title('Does the free-run error stay level, drift, or saturate?',
                 fontsize=11)
    ax.grid(True, which='both', alpha=0.3)
    ax.legend(fontsize=7.5, loc='center left', bbox_to_anchor=(1.01, 0.5))
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plots():
    import cva_plotting
    cva_plotting.set_show(False)
    names = ['chain', 'r6dof', 'hardening', 'onewell', 'chaotic']
    cases = {n: d for n in names if (d := load_case(n)) is not None}
    if not cases:
        log('nothing to plot yet')
        return
    text = tables(cases)
    (OUT / 'tables.txt').write_text(text, encoding='utf-8')
    print(text)

    # the chain at its in-between level 5, masses 1 and 6; r6dof at both
    # levels, mass 6 (all channels are in tables.txt)
    lin_rows = []
    if 'chain' in cases:
        d = cases['chain']
        i = len(d['labels']) - 1
        for ch in (0, 5):
            lin_rows.append((f"six-mass chain, {d['labels'][i]}, "
                             f"mass {ch + 1}", d, i, ch))
    if 'r6dof' in cases:
        d = cases['r6dof']
        for i, lab in enumerate(d['labels']):
            lin_rows.append((f'r6dof linear, {lab}, mass 6', d, i, 5))
    if lin_rows:
        plot_time_rows(lin_rows, 'Linear systems: acceleration, actual and '
                       'free-run network prediction for a new random input',
                       OUT / 'linear_time.png', span=0.04)
        plot_psd_rows(lin_rows, 'Linear systems: acceleration PSD',
                      OUT / 'linear_psd.png')

    duf_rows = []
    titles = dict(hardening='hardening Duffing', onewell='double well, '
                  'inside one well', chaotic='double well, chaotic')
    for n in ('hardening', 'onewell', 'chaotic'):
        if n in cases:
            d = cases[n]
            for i, lab in enumerate(d['labels']):
                duf_rows.append((f'{titles[n]}, {lab}', d, i, 0))
    if duf_rows:
        plot_time_rows(duf_rows, 'Duffing oscillators: acceleration, actual '
                       'and free-run network prediction for a new random '
                       'input', OUT / 'duffing_time.png', span=100.0)
        plot_psd_rows(duf_rows, 'Duffing oscillators: acceleration PSD',
                      OUT / 'duffing_psd.png')
    plot_error_growth(cases, OUT / 'error_growth.png')
    log(f'written to {OUT}/')


CASES = dict(chain=case_chain, r6dof=case_r6dof,
             hardening=lambda: case_duffing('hardening'),
             onewell=lambda: case_duffing('onewell'),
             chaotic=lambda: case_duffing('chaotic'))


def main(args=None):
    global QUICK, OUT
    args = list(sys.argv[1:] if args is None else args)
    if '--quick' in args:
        QUICK = True
        OUT = OUT.parent / 'nn_replicate_quick'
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
