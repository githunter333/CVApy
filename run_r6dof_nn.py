"""
run_r6dof_nn.py
===============
A neural network fitted to each r6dof record (cva_nn.NarxModel), against a
single linear model of the same form and against the local CVA sweep.

    python run_r6dof_nn.py                    # every record
    python run_r6dof_nn.py cubic "dead zone"  # some of them

For each record the network and the linear model are fitted to the first
40 s and tested on the last 20 s:

  * prediction: error one step ahead, and after running 2 ms, 10 ms, 0.1 s
    and 0.4 s ahead on the model's own predictions;
  * local modes: the network is linearised around every sweep window, with
    its slopes averaged over the span of that window's neighbours, and its
    local poles and mode shapes are compared with the ones the sweep fitted
    there. The scatter of the modes taken at single instants is given too.

Tables go to results/nn/tables.txt, one page per record to
results/nn/nn_<record>.png.
"""
import contextlib
import io
import sys
from pathlib import Path

import numpy as np

import cva_plotting
from cva_global import mac
from cva_nn import NarxModel, track
from run_r6dof_spectra import FS, RECORDS, load
from run_r6dof_sweep import F_MAX, NEIGHBORS, SKIP, slug, sweep

OUT = Path(__file__).parent / 'results' / 'nn'
T_SPLIT = 40.0
LAGS = 8
HORIZONS = [5, 10, 25, 250, 1000]        # samples: 2, 4, 10 ms, 0.1 s, 0.4 s
STEPS = 10                               # the network is tuned over this many


def per_doubling(lev, f):
    ok = np.isfinite(f)
    if ok.sum() < 20:
        return np.nan
    return float(100 * np.polyfit(np.log2(lev[ok]), f[ok], 1)[0]
                 / np.nanmedian(f))


def evaluate(label):
    u, y = load(RECORDS[label])
    u, y = u[SKIP:], y[SKIP:]
    ntr = int(round((T_SPLIT - SKIP / FS) * FS))
    # the sweep first: its parallel workers and PyTorch do not start well
    # in the other order
    r = sweep(label, 'time')
    lin = NarxModel.fit(u[:ntr], y[:ntr], FS, lags=LAGS, hidden=0)
    net = NarxModel.fit(u[:ntr], y[:ntr], FS, lags=LAGS)
    ut, yt = u[ntr:], y[ntr:]
    # the network as trained on one step, then tuned over STEPS
    one1 = float(net.one_step_error(ut, yt).mean())
    free1, _ = net.free_run_error(ut, yt, HORIZONS)
    tuned = net.tune(u[:ntr], y[:ntr], STEPS)
    ut, yt = u[ntr:], y[ntr:]
    e = dict(lin=lin, net=net, one1=one1, free_one=free1, tuned=tuned)
    e['one'] = (float(lin.one_step_error(ut, yt).mean()),
                float(net.one_step_error(ut, yt).mean()))
    e['free_lin'], e['n_starts'] = lin.free_run_error(ut, yt, HORIZONS)
    e['free_net'], _ = net.free_run_error(ut, yt, HORIZONS)

    # the sweep's windows, and the network linearised at the same samples
    cl, run = r['cl'], r['run']
    wins = [run.windows[w] for w in cl.use_idx]
    at = np.array([w.window_idx for w in wins]) + run.cfg.lags
    at = np.clip(at, LAGS + 1, len(y) - 1)
    t = at / FS + SKIP / FS
    lin_modes = lin.local_modes(u, y, at[:1], f_max=F_MAX)[0]
    ref = [f for f, z in zip(lin_modes['freq'], lin_modes['zeta'])
           if z < 0.05]
    for f0 in cl.ref_freq:
        if not any(abs(f0 - r0) < 0.03 * r0 for r0 in ref):
            ref.append(float(f0))
    ref = np.sort(ref)
    # slopes averaged over the span of the sweep's neighbours, centred on
    # the window, and at the single instant for comparison
    centre = at - run.cfg.lags // 2
    Fn, Zn, Sn = track(net.local_modes(u, y, centre, f_max=F_MAX,
                                       average=NEIGHBORS), ref)
    Fi, Zi, _ = track(net.local_modes(u, y, at, f_max=F_MAX), ref)
    Fl, Zl, Sl = track([lin_modes], ref)
    # the sweep's own tracks on the same reference list
    Fs = np.full_like(Fn, np.nan); Zs = np.full_like(Fn, np.nan)
    Ss = np.full_like(Sn, np.nan)
    shapes = cl.window_shapes() if len(cl.ref_freq) else None
    for j, f0 in enumerate(ref):
        if len(cl.ref_freq) == 0:
            break
        k = int(np.argmin(np.abs(cl.ref_freq - f0)))
        if abs(cl.ref_freq[k] - f0) < 0.03 * f0:
            Fs[:, j], Zs[:, j] = cl.track_freq[:, k], cl.track_zeta[:, k]
            Ss[:, j] = shapes[:, k]
    e.update(t=t, lev=r['lev'], ref=ref, Fn=Fn, Zn=Zn, Sn=Sn, Fi=Fi, Zi=Zi,
             Fl=Fl[0],
             Zl=Zl[0], Fs=Fs, Zs=Zs, Ss=Ss, test=t >= T_SPLIT)
    return e


def table(label, e):
    print(f"\n{'=' * 78}\n{label}: fitted on the first {T_SPLIT:.0f} s, "
          f"tested on the rest; {LAGS} lags, {e['n_starts']} free runs")
    print("  prediction error on the test part (rms error / rms response; "
          "1 = no better than predicting zero)")
    print(f"  {'':>22} {'one step':>10} " + ' '.join(
        f"{1000 * h / FS:>7.0f} ms" for h in HORIZONS))
    print(f"  {'single linear model':>22} {e['one'][0]:10.2e} "
          + ' '.join(f"{v:10.4f}" for v in e['free_lin']))
    print(f"  {'network, one step':>22} {e['one1']:10.2e} "
          + ' '.join(f"{v:10.4f}" for v in e['free_one']))
    print(f"  {f'tuned over {STEPS} steps':>22} {e['one'][1]:10.2e} "
          + ' '.join(f"{v:10.4f}" for v in e['free_net']))
    a, b = e['tuned']
    print(f"  (tuning: held-out error over {STEPS} steps "
          f"{np.sqrt(a):.4f} -> {np.sqrt(b):.4f}"
          + ("; no gain, the one-step network is kept)" if b >= a else ")"))
    print(f"  local modes: the tuned network's slopes averaged over "
          f"{NEIGHBORS} samples around each sweep window, against the "
          f"sweep's fit there ('instant' = the network at one sample)")
    print(f"  {'mode Hz':>8} | {'linear':>8} | {'network':>26} | "
          f"{'sweep':>26} | {'shape':>6} | {'per doubling of level':>22} | "
          f"{'instant':>16}")
    print(f"  {'':>8} | {'model':>8} | {'found':>6} {'median':>8} "
          f"{'scatter':>9} | {'found':>6} {'median':>8} {'scatter':>9} | "
          f"{'MAC':>6} | {'network':>10} {'sweep':>10} | "
          f"{'found':>6} {'scatter':>9}")
    for j, f0 in enumerate(e['ref']):
        fn, fs_ = e['Fn'][:, j], e['Fs'][:, j]
        both = np.isfinite(fn) & np.isfinite(fs_)
        m = (np.nanmedian(mac(e['Sn'][both, j], e['Ss'][both, j]))
             if both.sum() >= 3 else np.nan)

        def col(f):
            ok = np.isfinite(f)
            if not ok.any():
                return f"{'-':>6} {'-':>8} {'-':>9}"
            return (f"{100 * ok.mean():5.0f}% {np.nanmedian(f):8.2f} "
                    f"{np.nanstd(f):9.3f}")
        fl = e['Fl'][j]
        print(f"  {f0:8.1f} | "
              f"{fl if np.isfinite(fl) else float('nan'):8.2f} | "
              f"{col(fn)} | {col(fs_)} | {m:6.3f} | "
              f"{per_doubling(e['lev'], fn):+9.2f}% "
              f"{per_doubling(e['lev'], fs_):+9.2f}% | "
              f"{100 * np.isfinite(e['Fi'][:, j]).mean():5.0f}% "
              f"{np.nanstd(e['Fi'][:, j]):9.3f}")


def plot(label, e, save_path, min_found=0.2):
    import matplotlib.pyplot as plt
    show = [j for j in range(len(e['ref']))
            if max(np.isfinite(e['Fn'][:, j]).mean(),
                   np.isfinite(e['Fs'][:, j]).mean()) >= min_found]
    n = len(show) + 1
    fig, axes = plt.subplots(n, 3, figsize=(17, 2.7 * n + 0.8),
                             squeeze=False)
    ax = axes[0, 0]
    ms = [1000 * h / FS for h in HORIZONS]
    ax.loglog(ms, e['free_lin'], 'o--', color='k',
              label='single linear model')
    ax.loglog(ms, e['free_one'], 's:', color='tab:orange',
              label='network, trained on one step')
    ax.loglog(ms, e['free_net'], 'o-', color='tab:red',
              label=f'network, tuned over {STEPS} steps')
    ax.set_xlabel('time run ahead on the model\'s own predictions, ms')
    ax.set_ylabel('rms error / rms response')
    ax.set_title(f"Prediction on the last 20 s (one step ahead: linear "
                 f"{e['one'][0]:.1e}, network {e['one'][1]:.1e})",
                 fontsize=9, loc='left')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3, which='both')
    ax = axes[0, 1]
    ax.semilogy(e['t'], e['lev'] / np.median(e['lev']), color='0.3', lw=0.8,
                label='response level in each window / median')
    ax.axvline(T_SPLIT, color='tab:red', ls=':', lw=1.2,
               label='fitted on the left of this line, tested on the right')
    ax.set_xlabel('time, s')
    ax.set_title('Response level', fontsize=9, loc='left')
    ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3, which='both')
    axes[0, 2].axis('off')
    rel = e['lev'] / np.median(e['lev'])

    def limits(*vs):
        v = np.concatenate([x[np.isfinite(x)] for x in vs])
        if len(v) == 0:
            return 0, 1
        lo, hi = np.percentile(v, [2, 98])
        pad = 0.2 * (hi - lo) + 1e-9 + 1e-4 * abs(hi)
        return lo - pad, hi + pad

    for row, j in enumerate(show, start=1):
        f0 = e['ref'][j]
        for col, (N, S, L, scale, unit, what) in enumerate((
                (e['Fn'][:, j], e['Fs'][:, j], e['Fl'][j], 1.0, 'Hz',
                 'frequency'),
                (e['Zn'][:, j], e['Zs'][:, j], e['Zl'][j], 100.0,
                 '% of critical', 'damping'))):
            ax = axes[row, col]
            ax.plot(e['t'], scale * S, '.', color='0.6', ms=4,
                    label='local CVA sweep, each window')
            ax.plot(e['t'], scale * N, '.', color='tab:red', ms=3,
                    label='network, slopes averaged over the same window')
            if np.isfinite(L):
                ax.axhline(scale * L, color='k', ls='--', lw=1.0,
                           label='single linear model')
            ax.axvline(T_SPLIT, color='tab:red', ls=':', lw=1.0)
            ax.set_ylim(*limits(scale * N, scale * S))
            ax.set_ylabel(unit)
            ax.ticklabel_format(axis='y', useOffset=False)
            ax.set_title(f"mode near {f0:.1f} Hz: {what} against time",
                         fontsize=9, loc='left')
            ax.grid(True, alpha=0.3)
            if row == 1:
                ax.legend(fontsize=7, loc='best')
        ax = axes[row, 2]
        ax.semilogx(rel, e['Fs'][:, j], '.', color='0.6', ms=4,
                    label=f"sweep: "
                          f"{per_doubling(e['lev'], e['Fs'][:, j]):+.2f}% "
                          f"per doubling")
        ax.semilogx(rel, e['Fn'][:, j], '.', color='tab:red', ms=3,
                    label=f"network: "
                          f"{per_doubling(e['lev'], e['Fn'][:, j]):+.2f}% "
                          f"per doubling")
        ax.set_ylim(*limits(e['Fn'][:, j], e['Fs'][:, j]))
        ax.set_ylabel('Hz')
        ax.ticklabel_format(axis='y', useOffset=False)
        ax.set_title(f"mode near {f0:.1f} Hz: frequency against response "
                     f"level", fontsize=9, loc='left')
        ax.legend(fontsize=7, loc='best')
        ax.grid(True, alpha=0.3, which='both')
    for a in axes[-1, :2]:
        a.set_xlabel('time, s')
    axes[-1, 2].set_xlabel('response level in the window / median')
    fig.suptitle(f"{label}: a network fitted to the first 40 s, and the "
                 f"local modes read from it", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.975))
    fig.savefig(save_path, dpi=110)
    plt.close(fig)


def main(only=None):
    cva_plotting.set_show(False)
    OUT.mkdir(parents=True, exist_ok=True)
    text = io.StringIO()
    res = {}
    for label in RECORDS:
        if only and label not in only:
            continue
        print(f"fitting {label} ...", flush=True)
        e = evaluate(label)
        res[label] = e
        with contextlib.redirect_stdout(text):
            table(label, e)
        plot(label, e, OUT / f"nn_{slug(label)}.png")
        (OUT / 'tables.txt').write_text(text.getvalue(), encoding='utf-8')
    print(text.getvalue())
    return res


if __name__ == '__main__':
    main(only=sys.argv[1:] or None)
