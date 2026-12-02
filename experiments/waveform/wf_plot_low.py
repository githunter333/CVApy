import sys, pickle; sys.path.insert(0, '../..')
import numpy as np, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from wf_sim import simulate
from wf_inv import rel, NOISE
FS = 2500.0; CH = 5
h = pickle.load(open('hom_bilin_0.pkl', 'rb')); lo = pickle.load(open('low_bilin_0.pkl', 'rb'))
old = {1.0: pickle.load(open('bl80.pkl', 'rb'))[('chain-made', 'network')][0], 4.0: pickle.load(open('bl80_lev4.pkl', 'rb'))['from zero'][0]}
t = np.arange(1250) / FS; k = t < 0.15
fig, ax = plt.subplots(3, 3, figsize=(19, 11), sharex=True)
for i, lev in enumerate((0.3, 1.0, 4.0)):
    des = h[lev]['tgt']
    yl, _ = simulate(h[lev]['lin']['u'], cubic=0.0, softness=0.8, noise=NOISE)
    cols = [(dict(y=yl, e=rel(yl[:, CH], des)), 'linear control', 'tab:orange'),
            (old.get(lev), 'network as first trained', 'tab:blue'),
            (h[lev]['rows'][0], 'scale-free network, no level input', 'tab:green')]
    lim = 1.15 * max(abs(des).max(), abs(yl[k, CH]).max())
    for j, (row, lab, col) in enumerate(cols):
        a = ax[i, j]
        if row is None:
            a.text(0.5, 0.5, 'not run at this level', ha='center', transform=a.transAxes); a.set_title(f'{lev:g}x level: {lab}', fontsize=9); continue
        a.plot(t[k], des[k], 'k', lw=2.2, label='desired')
        a.plot(t[k], row['y'][k, CH], color=col, lw=1.1, label='achieved (first try)')
        a.plot(t[k], des[k] - row['y'][k, CH] - 1.6 * lim, color='tab:red', lw=0.8, label='error, shifted down')
        a.set_ylim(-2.6 * lim, lim); a.set_title(f'{lev:g}x level: {lab}, error {row["e"]:.1%}', fontsize=9)
        a.legend(fontsize=8, loc='upper right')
    ax[i, 0].set_ylabel('mass 6 acceleration')
for a in ax[-1]: a.set_xlabel('time, s')
fig.suptitle('Chain with the joint 80% softer in tension: desired waveform at mass 6 and what each drive achieved', fontsize=12)
fig.tight_layout(); fig.savefig('waveform_bilinear_scalefree.png', dpi=120)
