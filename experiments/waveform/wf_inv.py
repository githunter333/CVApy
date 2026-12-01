"""Find the force that gives a desired transient at mass 6, through a model,
then apply it to the true chain and see what comes out."""
import sys, time, pickle; sys.path.insert(0, '../..')
import numpy as np, torch
from wf_sim import FS, simulate, training_force, burst
from cva_nn import NarxModel

torch.set_default_dtype(torch.float64)
CH = 5                       # control channel: mass 6
LAM = 1e-4                   # penalty on drive size
NOISE = 0.005                # measurement noise on the rig

def rollout(m, u):
    D, M = m.taps, m.reach
    z = torch.zeros(m.n_out); zu = torch.zeros(1)
    hist = [z] * M
    out = []
    for t in range(len(u)):
        x = torch.cat([hist[d - 1] for d in D] + [u[t:t + 1]]
                      + [u[t - d:t - d + 1] if t >= d else zu for d in D])
        yv = m._forward_t(x[None])[0]
        out.append(yv)
        hist = [yv] + hist[:-1]
    return torch.stack(out)

def solve(m, target, u0, scale, iters=60):
    """Force whose model response at CH matches `target`."""
    if m.net is not None:
        for p in m.net.parameters():
            p.requires_grad_(False)
    tg = torch.from_numpy(target); ts = float((target ** 2).mean())
    v = torch.tensor(u0 / scale, requires_grad=True)
    opt = torch.optim.LBFGS([v], max_iter=iters, history_size=30,
                            line_search_fn='strong_wolfe', tolerance_grad=1e-12, tolerance_change=1e-14)
    def closure():
        opt.zero_grad()
        y = rollout(m, v * scale)
        loss = ((y[:, CH] - tg) ** 2).mean() / ts + LAM * (v ** 2).mean()
        loss.backward()
        return loss
    opt.step(closure)
    with torch.no_grad():
        y = rollout(m, v * scale)
        fit = float(torch.sqrt(((y[:, CH] - tg) ** 2).mean() / ts))
    return v.detach().numpy() * scale, y.numpy(), fit

def rel(a, b):
    return float(np.sqrt(((a - b) ** 2).mean() / (b ** 2).mean()))

if __name__ == '__main__':
    mods = pickle.load(open('models_4_10.pkl', 'rb'))
    ul = 0.1 * training_force(20.0, seed=3)          # low-level characterisation
    low = NarxModel.fit(ul, simulate(ul, noise=NOISE)[0], FS, lags=4, hidden=0)
    models = [('linear, low-level record', low), ('linear, same record', mods['lin']),
              ('network', mods['net'])]
    res = {}
    for lev in [float(a) for a in sys.argv[1:]] or [1.0, 4.0]:
        u_true = burst(lev, seed=21)
        y_des, d_des = simulate(u_true)
        tgt = y_des[:, CH]
        print(f'\nlevel {lev}: desired peak stretch {abs(d_des).max():.2e} (training peak {mods["peak"]:.2e})', flush=True)
        for name, m in models:
            t0 = time.time()
            u = np.zeros(len(tgt)); want = tgt.copy(); rows = []
            for it in range(4):
                u, ym, fit = solve(m, want, u, lev)
                ya, da = simulate(u, noise=NOISE, seed=100 + it)
                rows.append(dict(u=u, y=ya, e=rel(ya[:, CH], tgt), eall=rel(ya, y_des),
                                 eu=rel(u, u_true), peak=abs(da).max(), fit=fit))
                print(f'  {name:26s} pass {it}: model fit {fit:.3f}; on the chain: mass 6 error {rows[-1]["e"]:.3f}, '
                      f'all six {rows[-1]["eall"]:.3f}, drive against true {rows[-1]["eu"]:.3f}, '
                      f'peak stretch {rows[-1]["peak"]:.2e}  ({time.time()-t0:.0f} s)', flush=True)
                # next pass: ask the model for its own response plus the measured error
                want = ym[:, CH] + (tgt - ya[:, CH])
            res[(lev, name)] = rows
        res[(lev, 'true')] = dict(u=u_true, y=y_des)
    pickle.dump(res, open('inv.pkl', 'wb'))
