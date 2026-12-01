"""The waveform trial on a bilinear joint: the spring between masses 4 and 5
is softer in tension than in compression by `softness` (no cubic term).

    python wf_bilin.py 0.8
"""
import sys, time, pickle; sys.path.insert(0, '../..')
import numpy as np
from wf_sim import FS, simulate, training_force, burst
from wf_inv import solve, rel, CH, NOISE
from cva_nn import NarxModel

soft = float(sys.argv[1])
sim = lambda u, **k: simulate(u, cubic=0.0, softness=soft, **k)
tag = f'bl{int(round(100 * soft))}'
u = training_force(60.0)
y, d = sim(u, noise=NOISE)
print(f'softness {soft}: training 60 s, in tension {np.mean(d > 0):.0%} of the time', flush=True)
t = time.time()
lin = NarxModel.fit(u, y, FS, lags=4, hidden=0)
net = NarxModel.fit(u, y, FS, lags=4, steps=10, holdout='spread')
print(f'fitted in {time.time()-t:.0f} s; one step: linear {lin.one_step_error(u, y).mean():.4f}, '
      f'network {net.one_step_error(u, y).mean():.4f}', flush=True)

def whole(m, ub, yb):
    M = m.reach
    p = m.free_run(np.r_[np.zeros(M), ub], np.vstack([np.zeros((M, 6)), yb]), np.array([M]), len(ub))[0]
    return rel(p, yb)
for lev in (0.3, 1, 4):
    for seed in (11, 12):
        ub = burst(lev, seed=seed); yb, _ = sim(ub)
        print(f'burst level {lev:4.1f} seed {seed}: run alone 0.5 s, error: linear {whole(lin, ub, yb):.3f}, '
              f'network {whole(net, ub, yb):.3f}', flush=True)

res = dict(soft=soft)
u_true = burst(1.0, seed=21)
y_des, _ = sim(u_true)
y_lin, _ = simulate(u_true, cubic=0.0)
print(f'joint changes the target at mass 6 by {rel(y_lin[:, CH], y_des[:, CH]):.0%}', flush=True)
n = len(u_true); tt = np.arange(n) / FS; s0 = np.clip(tt - 0.02, 0, None)
hand = np.zeros(n)
for f, a, z, ph in [(90, 1.0, 0.03, 0.0), (160, 0.8, 0.03, 1.0), (310, 0.7, 0.02, 2.0), (520, 0.5, 0.02, 0.5)]:
    hand += a * np.exp(-2 * np.pi * f * z * s0) * np.sin(2 * np.pi * f * s0 + ph) * (tt >= 0.02) * (1 - np.exp(-s0 / 0.004))
hand *= 0.5 * np.abs(y_des[:, CH]).max() / np.abs(hand).max()
for tname, tgt, ut in [('chain-made', y_des[:, CH], u_true), ('hand-made', hand, None)]:
    res[(tname, 'target')] = tgt
    for name, m in [('linear', lin), ('network', net)]:
        uu = np.zeros(n); want = tgt.copy(); rows = []
        for it in range(4):
            uu, ym, fit = solve(m, want, uu, 1.0, iters=100)
            ya, _ = sim(uu, noise=NOISE, seed=100 + it)
            rows.append(dict(u=uu, y=ya, e=rel(ya[:, CH], tgt), fit=fit,
                             eu=np.nan if ut is None else rel(uu, ut)))
            print(f'  {tname:10s} {name:8s} pass {it}: model fit {fit:.3f}; on the chain: mass 6 error '
                  f'{rows[-1]["e"]:.3f}, drive against true {rows[-1]["eu"]:.3f}, drive peak {abs(uu).max():.2f}', flush=True)
            want = ym[:, CH] + (tgt - ya[:, CH])
        res[(tname, name)] = rows
res['u_true'] = u_true
pickle.dump(res, open(f'{tag}.pkl', 'wb'))
pickle.dump(dict(lin=lin, net=net), open(f'models_{tag}.pkl', 'wb'))
