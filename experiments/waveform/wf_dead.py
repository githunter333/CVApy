"""The waveform trial on a dead zone: the spring between masses 4 and 5 gives
no force while its stretch is within +/- GAP (no cubic term).

    python wf_dead.py
"""
import sys, time, pickle; sys.path.insert(0, '../..')
import numpy as np
from wf_sim import FS, simulate, training_force, burst
from wf_inv import solve, rel, CH, NOISE
from cva_nn import NarxModel

GAP = 5e-8
sim = lambda u, **k: simulate(u, cubic=0.0, gap=GAP, **k)
u = training_force(60.0)
y, d = sim(u, noise=NOISE)
print(f'gap {GAP}: training 60 s, inside the gap {np.mean(abs(d) < GAP):.0%} of the time, '
      f'peak stretch {abs(d).max() / GAP:.0f} gaps', flush=True)
t = time.time()
lin = NarxModel.fit(u, y, FS, lags=4, hidden=0)
net = NarxModel.fit(u, y, FS, lags=4, steps=10, holdout='spread')
ul = 0.1 * training_force(20.0, seed=3)
low = NarxModel.fit(ul, sim(ul, noise=NOISE)[0], FS, lags=4, hidden=0)
print(f'fitted in {time.time()-t:.0f} s; one step: linear {lin.one_step_error(u, y).mean():.4f}, '
      f'network {net.one_step_error(u, y).mean():.4f}', flush=True)
pickle.dump(dict(lin=lin, net=net, low=low), open('models_dead.pkl', 'wb'))

def whole(m, ub, yb):
    M = m.reach
    p = m.free_run(np.r_[np.zeros(M), ub], np.vstack([np.zeros((M, 6)), yb]), np.array([M]), len(ub))[0]
    return rel(p, yb)
for lev in (0.3, 1, 4):
    for seed in (11, 12):
        ub = burst(lev, seed=seed); yb, db = sim(ub)
        print(f'burst level {lev:4.1f} seed {seed} (peak {abs(db).max() / GAP:.1f} gaps): run alone 0.5 s, error: '
              f'linear {whole(lin, ub, yb):.3f}, network {whole(net, ub, yb):.3f}', flush=True)

res = {}
n = 1250; tt = np.arange(n) / FS; s0 = np.clip(tt - 0.02, 0, None)
hand = np.zeros(n)
for f, a, z, ph in [(90, 1.0, 0.03, 0.0), (160, 0.8, 0.03, 1.0), (310, 0.7, 0.02, 2.0), (520, 0.5, 0.02, 0.5)]:
    hand += a * np.exp(-2 * np.pi * f * z * s0) * np.sin(2 * np.pi * f * s0 + ph) * (tt >= 0.02) * (1 - np.exp(-s0 / 0.004))
targets = []
for lev in (1.0, 4.0):
    ut = burst(lev, seed=21); yd, dd = sim(ut); y0, _ = simulate(ut, cubic=0.0)
    print(f'{lev}x target: peak stretch {abs(dd).max() / GAP:.1f} gaps; the gap changes it at mass 6 by '
          f'{rel(y0[:, CH], yd[:, CH]):.0%}', flush=True)
    targets.append((f'chain-made {lev:g}x', yd[:, CH], ut, lev))
targets.append(('hand-made', hand * 0.5 * np.abs(targets[1][1]).max() / np.abs(hand).max(), None, 4.0))
for tname, tgt, ut, scale in targets:
    res[(tname, 'target')] = tgt
    for name, m in [('linear, low-level', low), ('linear, same record', lin), ('network', net)]:
        uu = np.zeros(n); want = tgt.copy(); rows = []
        for it in range(4):
            uu, ym, fit = solve(m, want, uu, scale, iters=150)
            ya, da = sim(uu, noise=NOISE, seed=100 + it)
            ok = np.isfinite(ya).all()
            rows.append(dict(u=uu, y=ya, e=rel(ya[:, CH], tgt) if ok else np.nan, fit=fit,
                             eu=np.nan if ut is None else rel(uu, ut)))
            print(f'  {tname:16s} {name:20s} pass {it}: model fit {fit:.3f}; on the chain: mass 6 error '
                  f'{rows[-1]["e"]:.3f}, drive against true {rows[-1]["eu"]:.3f}, drive peak {abs(uu).max():.2f}', flush=True)
            if not ok or rows[-1]['e'] > 20: break
            want = ym[:, CH] + (tgt - ya[:, CH])
        res[(tname, name)] = rows
pickle.dump(res, open('dead.pkl', 'wb'))
