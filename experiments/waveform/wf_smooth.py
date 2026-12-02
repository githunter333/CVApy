"""A joint like the dumbbell's as described: bilinear in kind but on a
smooth curve (softer in tension), with or without hysteresis. Three forms
of the network: plain, scale-free told the level, scale-free not told.

    python wf_smooth.py smooth plain      # smooth | hyst ; plain | told | untold
"""
import sys, time, pickle; sys.path.insert(0, '../..')
import numpy as np, torch
torch.set_num_threads(1)
from wf_sim import FS, simulate, training_force, burst
from wf_inv import solve, rel, CH, NOISE
from cva_nn import NarxModel

system, form = sys.argv[1], sys.argv[2]
kw = dict(softness=0.8, smooth=1e-7, hyst=0.3 if system == 'hyst' else 0.0)
opt = dict(plain={}, told=dict(scale_free=0.02), untold=dict(scale_free=1e-3, level_input=False))[form]
sim = lambda u, **k: simulate(u, cubic=0.0, **kw, **k)
tag = f'sm_{system}_{form}'
u = training_force(60.0); y, st = sim(u, noise=NOISE)
t = time.time()
lin = NarxModel.fit(u, y, FS, lags=4, hidden=0)
net = NarxModel.fit(u, y, FS, lags=4, steps=10, holdout='spread', **opt)
print(f'{tag}: stretch rms {st.std():.2g}; fitted in {time.time()-t:.0f} s; one step: linear {lin.one_step_error(u, y).mean():.4f}, network {net.one_step_error(u, y).mean():.4f}', flush=True)
def whole(m, ub, yb):
    M = m.reach
    p = m.free_run(np.r_[np.zeros(M), ub], np.vstack([np.zeros((M, 6)), yb]), np.array([M]), len(ub))[0]
    return rel(p, yb)
alone = {}
for lev in (0.1, 0.3, 1, 4):
    e = []
    for seed in (11, 12):
        ub = burst(lev, seed=seed); yb, _ = sim(ub); e.append((whole(lin, ub, yb), whole(net, ub, yb)))
    alone[lev] = e
    print(f'burst level {lev:4.1f}: run alone 0.5 s, error: linear {e[0][0]:.3f}, {e[1][0]:.3f}; network {e[0][1]:.3f}, {e[1][1]:.3f}', flush=True)
out = dict(alone=alone)
for lev in (0.3, 1.0, 4.0):
    u_true = burst(lev, seed=21); y_des, _ = sim(u_true); tgt = y_des[:, CH]
    u0, _, _ = solve(lin, tgt, np.zeros(len(tgt)), lev, iters=100)
    ya, _ = sim(u0, noise=NOISE); el = rel(ya[:, CH], tgt)
    uu = np.zeros(len(tgt)); want = tgt.copy(); rows = []
    for it in range(3):
        uu, ym, fit = solve(net, want, uu, lev, iters=200)
        ya, _ = sim(uu, noise=NOISE, seed=100 + it)
        rows.append(dict(u=uu, y=ya, e=rel(ya[:, CH], tgt)))
        print(f'target {lev}x (linear control {el:.3f}): pass {it}: model fit {fit:.3f}; on the chain {rows[-1]["e"]:.3f}', flush=True)
        want = ym[:, CH] + (tgt - ya[:, CH])
    out[lev] = dict(tgt=tgt, rows=rows, lin=dict(u=u0, y=ya, e=el))
pickle.dump(out, open(f'{tag}.pkl', 'wb'))
