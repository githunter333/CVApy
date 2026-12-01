"""A desired waveform the chain did not produce: a sum of decaying sines at mass 6."""
import sys, pickle; sys.path.insert(0, '../..')
import numpy as np
from wf_sim import FS, simulate, training_force
from wf_inv import solve, rel, CH, NOISE
from cva_nn import NarxModel

mods = pickle.load(open('models_4_10.pkl', 'rb'))
ul = 0.1 * training_force(20.0, seed=3)
low = NarxModel.fit(ul, simulate(ul, noise=NOISE)[0], FS, lags=4, hidden=0)
ref = pickle.load(open('inv.pkl', 'rb'))[(4.0, 'true')]['y'][:, CH]
n = 1250; t = np.arange(n) / FS; t0 = 0.02
tgt = np.zeros(n)
for f, a, z, ph in [(90, 1.0, 0.03, 0.0), (160, 0.8, 0.03, 1.0), (310, 0.7, 0.02, 2.0), (520, 0.5, 0.02, 0.5)]:
    s = np.clip(t - t0, 0, None)
    tgt += a * np.exp(-2 * np.pi * f * z * s) * np.sin(2 * np.pi * f * s + ph) * (t >= t0) * (1 - np.exp(-s / 0.004))
tgt *= 0.5 * np.abs(ref).max() / np.abs(tgt).max()
out = dict(tgt=tgt)
for name, m in [('linear, low-level record', low), ('network', mods['net'])]:
    u = np.zeros(n); want = tgt.copy(); rows = []
    for it in range(3):
        u, ym, fit = solve(m, want, u, 4.0, iters=150)
        ya, da = simulate(u, noise=NOISE, seed=200 + it)
        e = rel(ya[:, CH], tgt) if np.isfinite(ya).all() else np.nan
        rows.append(dict(u=u, y=ya, e=e, peak=abs(da).max()))
        print(f'{name:26s} pass {it}: model fit {fit:.3f}; on the chain: mass 6 error {e:.3f}, '
              f'peak stretch {abs(da).max():.2e}, drive peak {abs(u).max():.2f}', flush=True)
        if not np.isfinite(e): break
        want = ym[:, CH] + (tgt - ya[:, CH])
    out[name] = rows
pickle.dump(out, open('syn_half.pkl', 'wb'))
