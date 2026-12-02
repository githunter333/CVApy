"""Dead zone again: the network solve started from the same-record linear
model's drive instead of from zero, with more iterations."""
import sys, pickle; sys.path.insert(0, '../..')
import numpy as np
from wf_sim import simulate
from wf_inv import solve, rel, CH, NOISE

GAP = 5e-8
sim = lambda u, **k: simulate(u, cubic=0.0, gap=GAP, **k)
m = pickle.load(open('models_dead.pkl', 'rb')); res = pickle.load(open('dead.pkl', 'rb'))
out = {}
for tname, scale in [('chain-made 1x', 1.0), ('chain-made 4x', 4.0), ('hand-made', 4.0)]:
    tgt = res[(tname, 'target')]
    uu = res[(tname, 'linear, same record')][0]['u']; want = tgt.copy(); rows = []
    for it in range(4):
        uu, ym, fit = solve(m['net'], want, uu, scale, iters=300)
        ya, _ = sim(uu, noise=NOISE, seed=100 + it)
        rows.append(dict(u=uu, y=ya, e=rel(ya[:, CH], tgt), fit=fit))
        print(f'{tname:14s} network from the linear drive, pass {it}: model fit {fit:.3f}; on the chain {rows[-1]["e"]:.3f}, '
              f'drive peak {abs(uu).max():.2f}', flush=True)
        want = ym[:, CH] + (tgt - ya[:, CH])
    out[tname] = rows
pickle.dump(out, open('dead2.pkl', 'wb'))
