"""
Conditional Lyapunov exponent on randomly forced Duffing oscillators.

A double-well oscillator under a band-limited random force, at a range of
force levels, and a hardening oscillator for comparison. For each record
the exponent is estimated from the measured force and displacement (2%
measurement noise on both) and set against the true value from the
variational equation. Weakly forced, the double well stays near one well
and forgets its starting state; forced harder it crosses between the wells
and the exponent turns positive.

Writes to results/chaos/:
    chaos_sweep.png          estimated and true exponent against force level
    chaos_<case>.png         the page of plot_chaos for two cases, each with
                             three repeated runs of the same drive
    chaos_tables.txt         the tables
"""
import contextlib
import io
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import cva_plotting
from cva_chaos import analyze_forced_chaos, plot_chaos
from cva_sim import simulate_duffing

cva_plotting.set_show(False)
OUT = Path('results/chaos')
DOUBLE_WELL = dict(alpha=-1.0, beta=1.0, delta=0.1)
HARDENING = dict(alpha=1.0, beta=1.0, delta=0.2, sigma=0.5)
SIGMAS = [0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.6, 0.8, 1.0, 1.5]
NOISE = 0.02


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    log = io.StringIO()
    rows = []
    for s in SIGMAS:
        r = simulate_duffing(duration=1500.0, sigma=s, noise=NOISE,
                             **DOUBLE_WELL)
        ch = analyze_forced_chaos(r.inputd, r.datout, r.fs,
                                  label=f"double well, force rms {s}")
        with contextlib.redirect_stdout(log):
            ch.table()
            print(f"  true lambda {r.lyap:.4g} 1/s")
        rows.append((s, r.lyap, ch.jac.lam, ch.jac.se, ch.twin.lam,
                     ch.twin.se, ch.verdict))
        print(f"sigma {s:4.2f}: true {r.lyap:+.4f}, jacobian "
              f"{ch.jac.lam:+.4f} ± {ch.jac.se:.4f}, twin {ch.twin.lam:+.4f}"
              f"  -> {ch.verdict}")

    a = np.array([r[:6] for r in rows])
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.plot(a[:, 0], a[:, 1], 'k-o', label='true (variational equation)')
    ax.errorbar(a[:, 0] * 0.985, a[:, 2], 2 * a[:, 3], fmt='s',
                color='tab:blue', capsize=3, label='jacobian, ±2 s.e.')
    ax.errorbar(a[:, 0] * 1.015, a[:, 4], 2 * a[:, 5], fmt='^',
                color='tab:orange', capsize=3, label='twin, ±2 s.e.')
    ax.axhline(0, color='0.3', lw=0.8)
    ax.set_xlabel('rms of the random force')
    ax.set_ylabel('conditional Lyapunov exponent λ, 1/s')
    ax.set_title('Double-well Duffing under a measured random force '
                 f'({NOISE:.0%} measurement noise)', fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / 'chaos_sweep.png', dpi=130)

    for name, kw in [('double_well', dict(sigma=1.0, **DOUBLE_WELL)),
                     ('hardening', HARDENING)]:
        runs = [simulate_duffing(duration=1000.0, noise=NOISE / 2, skip=0.0,
                                 x0=(0.1 + 1e-4 * k, 0.0),
                                 noise_seed=10 + k, **kw) for k in range(3)]
        ch = analyze_forced_chaos(runs[0].inputd, runs[0].datout,
                                  runs[0].fs, label=name.replace('_', ' '),
                                  replicas=[r.datout for r in runs],
                                  replica_inputs=[r.inputd for r in runs])
        with contextlib.redirect_stdout(log):
            ch.table()
            print(f"  true lambda {runs[0].lyap:.4g} 1/s")
        plot_chaos(ch, save_path=OUT / f'chaos_{name}.png')
        print(f"{name}: {ch.verdict}")

    (OUT / 'chaos_tables.txt').write_text(log.getvalue(), encoding='utf-8')
    print(f"written to {OUT}/")


if __name__ == '__main__':
    main()
