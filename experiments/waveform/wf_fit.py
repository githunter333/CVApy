"""Fit the linear model and the network to a random record of the cubic chain,
and test both run alone over whole bursts they have not seen."""
import sys, time, pickle; sys.path.insert(0, '../..')
import numpy as np
from wf_sim import FS, simulate, training_force, burst
from cva_nn import NarxModel

lags = int(sys.argv[1]) if len(sys.argv) > 1 else 4
steps = int(sys.argv[2]) if len(sys.argv) > 2 else 10
u = training_force(60.0)
y, d = simulate(u, noise=0.005)
print(f'training: 60 s, stretch rms {d.std():.2e}, peak {abs(d).max():.2e}', flush=True)
t = time.time()
lin = NarxModel.fit(u, y, FS, lags=lags, hidden=0)
net = NarxModel.fit(u, y, FS, lags=lags, steps=steps, holdout='spread')
print(f'fitted in {time.time()-t:.0f} s; one step: linear '
      f'{lin.one_step_error(u, y).mean():.4f}, network {net.one_step_error(u, y).mean():.4f}', flush=True)
pickle.dump(dict(lin=lin, net=net, peak=abs(d).max()), open(f'models_{lags}_{steps}.pkl', 'wb'))

def whole(m, ub, yb):
    M = m.reach
    pad = np.zeros((M, 6)); up = np.r_[np.zeros(M), ub]
    p = m.free_run(up, np.vstack([pad, yb]), np.array([M]), len(ub))[0]
    return np.sqrt(((p - yb) ** 2).mean() / (yb ** 2).mean())

for lev in (0.3, 1, 2, 4):
    for seed in (11, 12):
        ub = burst(lev, seed=seed)
        yb, db = simulate(ub)
        print(f'burst level {lev:4.1f} seed {seed}: peak stretch {abs(db).max():.2e}; '
              f'whole 0.5 s run alone, error: linear {whole(lin, ub, yb):.3f}, network {whole(net, ub, yb):.3f}', flush=True)
