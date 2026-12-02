"""Low-level accuracy: the network fitted in scale-free form, on the 80%
bilinear joint and on the dead zone.

    python wf_low.py bilin 1      # 1 = errors as a share of the local level
"""
import sys, time, pickle; sys.path.insert(0, '../..')
import numpy as np
from wf_sim import FS, simulate, training_force, burst
from wf_inv import solve, rel, CH, NOISE
from cva_nn import NarxModel

system, weighted = sys.argv[1], int(sys.argv[2])
kw = dict(softness=0.8) if system == 'bilin' else dict(gap=5e-8)
sim = lambda u, **k: simulate(u, cubic=0.0, **kw, **k)
tag = f'hom_{system}_{weighted}'
u = training_force(60.0); y, _ = sim(u, noise=NOISE)
t = time.time()
lin = NarxModel.fit(u, y, FS, lags=4, hidden=0)
net = NarxModel.fit(u, y, FS, lags=4, steps=10, holdout='spread', scale_free=1e-3, level_input=False,
                    weight='level' if weighted else None, weight_span=250 if weighted else 0)
print(f'{tag}: fitted in {time.time()-t:.0f} s; one step {net.one_step_error(u, y).mean():.4f}', flush=True)
pickle.dump(dict(net=net, lin=lin), open(f'models_{tag}.pkl', 'wb'))
def whole(m, ub, yb):
    M = m.reach
    p = m.free_run(np.r_[np.zeros(M), ub], np.vstack([np.zeros((M, 6)), yb]), np.array([M]), len(ub))[0]
    return rel(p, yb)
for lev in (0.1, 0.3, 1, 4):
    e = []
    for seed in (11, 12):
        ub = burst(lev, seed=seed); yb, _ = sim(ub); e.append(whole(net, ub, yb))
    print(f'burst level {lev:4.1f}: run alone 0.5 s, error {e[0]:.3f}, {e[1]:.3f}', flush=True)
out = {}
for lev in (0.3, 1.0, 4.0):
    u_true = burst(lev, seed=21); y_des, _ = sim(u_true); tgt = y_des[:, CH]
    u0, _, _ = solve(lin, tgt, np.zeros(len(tgt)), lev, iters=100)
    ya, _ = sim(u0, noise=NOISE); el = rel(ya[:, CH], tgt)
    uu = u0 if system == 'dead' else np.zeros(len(tgt)); want = tgt.copy(); rows = []
    for it in range(3):
        uu, ym, fit = solve(net, want, uu, lev, iters=200)
        ya, _ = sim(uu, noise=NOISE, seed=100 + it)
        rows.append(dict(u=uu, y=ya, e=rel(ya[:, CH], tgt)))
        print(f'target {lev}x (linear control {el:.3f}): pass {it}: model fit {fit:.3f}; on the chain {rows[-1]["e"]:.3f}', flush=True)
        want = ym[:, CH] + (tgt - ya[:, CH])
    out[lev] = dict(tgt=tgt, rows=rows, lin=dict(u=u0, e=el))
pickle.dump(out, open(f'{tag}.pkl', 'wb'))
