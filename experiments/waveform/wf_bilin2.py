"""80% bilinear joint again: a target at 4x level, where the network runs alone
well, with the solver started from zero and from the linear model's drive."""
import sys, pickle; sys.path.insert(0, '../..')
import numpy as np
from wf_sim import FS, simulate, burst
from wf_inv import solve, rel, CH, NOISE

soft = 0.8; lev = float(sys.argv[1]) if len(sys.argv) > 1 else 4.0
sim = lambda u, **k: simulate(u, cubic=0.0, softness=soft, **k)
m = pickle.load(open('models_bl80.pkl', 'rb'))
u_true = burst(lev, seed=21); y_des, _ = sim(u_true); tgt = y_des[:, CH]
out = dict(tgt=tgt, u_true=u_true)
ul, _, _ = solve(m['lin'], tgt, np.zeros(len(tgt)), lev, iters=100)
ya, _ = sim(ul, noise=NOISE); out['linear'] = [dict(u=ul, y=ya, e=rel(ya[:, CH], tgt))]
print(f'linear first try: {rel(ya[:, CH], tgt):.3f}', flush=True)
for start, u0 in [('from zero', np.zeros(len(tgt))), ('from the linear drive', ul)]:
    uu = u0; want = tgt.copy(); rows = []
    for it in range(4):
        uu, ym, fit = solve(m['net'], want, uu, lev, iters=200)
        ya, _ = sim(uu, noise=NOISE, seed=100 + it)
        rows.append(dict(u=uu, y=ya, e=rel(ya[:, CH], tgt)))
        print(f'network, {start}, pass {it}: model fit {fit:.3f}; on the chain {rows[-1]["e"]:.3f}, '
              f'drive against true {rel(uu, u_true):.3f}', flush=True)
        want = ym[:, CH] + (tgt - ya[:, CH])
    out[start] = rows
pickle.dump(out, open(f'bl80_lev{lev:g}.pkl', 'wb'))
