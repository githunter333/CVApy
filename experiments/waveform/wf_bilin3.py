"""80% bilinear joint: the network trained with errors as a share of the local
level, so the quiet stretches count; then the 1x target again."""
import sys, time, pickle; sys.path.insert(0, '../..')
import numpy as np
from wf_sim import FS, simulate, training_force, burst
from wf_inv import solve, rel, CH, NOISE
from cva_nn import NarxModel

soft = 0.8
sim = lambda u, **k: simulate(u, cubic=0.0, softness=soft, **k)
u = training_force(60.0); y, _ = sim(u, noise=NOISE)
t = time.time()
net = NarxModel.fit(u, y, FS, lags=4, steps=10, holdout='spread', weight='level', weight_span=250)
print(f'fitted in {time.time()-t:.0f} s', flush=True)
pickle.dump(dict(net=net), open('models_bl80w.pkl', 'wb'))
def whole(m, ub, yb):
    M = m.reach
    p = m.free_run(np.r_[np.zeros(M), ub], np.vstack([np.zeros((M, 6)), yb]), np.array([M]), len(ub))[0]
    return rel(p, yb)
for lev in (0.3, 1, 4):
    for seed in (11, 12):
        ub = burst(lev, seed=seed); yb, _ = sim(ub)
        print(f'burst level {lev:4.1f} seed {seed}: run alone 0.5 s, error: network (level weighted) {whole(net, ub, yb):.3f}', flush=True)
out = {}
for lev in (1.0, 4.0):
    u_true = burst(lev, seed=21); y_des, _ = sim(u_true); tgt = y_des[:, CH]
    uu = np.zeros(len(tgt)); want = tgt.copy(); rows = []
    for it in range(4):
        uu, ym, fit = solve(net, want, uu, lev, iters=200)
        ya, _ = sim(uu, noise=NOISE, seed=100 + it)
        rows.append(dict(u=uu, y=ya, e=rel(ya[:, CH], tgt)))
        print(f'level {lev}: pass {it}: model fit {fit:.3f}; on the chain {rows[-1]["e"]:.3f}, drive against true {rel(uu, u_true):.3f}', flush=True)
        want = ym[:, CH] + (tgt - ya[:, CH])
    out[lev] = dict(tgt=tgt, rows=rows)
pickle.dump(out, open('bl80w.pkl', 'wb'))
