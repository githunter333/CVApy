import pickle, numpy as np, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
FS = 2500.0; CH = 5
r = pickle.load(open('dead.pkl', 'rb')); r2 = pickle.load(open('dead2.pkl', 'rb'))
L = 'linear, same record'
names = [('chain-made 1x', 'Chain-made target, 1x level'), ('chain-made 4x', 'Chain-made target, 4x level'), ('hand-made', 'Hand-made target')]
t = np.arange(1250) / FS; k = t < 0.15
fig, ax = plt.subplots(3, 3, figsize=(19, 11), sharex=True)
for i, (key, name) in enumerate(names):
    des = r[(key, 'target')]
    cols = [(r[(key, L)][0], 'linear control (same record)', 'tab:orange'),
            (r[(key, 'network')][0], 'network control, solver from zero', 'tab:blue'),
            (r2[key][0], 'network control, solver from the linear drive', 'tab:green')]
    lim = 1.15 * max(abs(des).max(), max(abs(c[0]['y'][k, CH]).max() for c in cols))
    for j, (row, lab, col) in enumerate(cols):
        a = ax[i, j]
        a.plot(t[k], des[k], 'k', lw=2.2, label='desired')
        a.plot(t[k], row['y'][k, CH], color=col, lw=1.1, label='achieved (first try)')
        a.plot(t[k], des[k] - row['y'][k, CH] - 1.6 * lim, color='tab:red', lw=0.8, label='error, shifted down')
        a.set_ylim(-2.6 * lim, lim); a.set_title(f'{name}: {lab}, error {row["e"]:.0%}', fontsize=9)
        a.legend(fontsize=8, loc='upper right')
    ax[i, 0].set_ylabel('mass 6 acceleration')
for a in ax[-1]: a.set_xlabel('time, s')
fig.suptitle('Six-mass chain with a dead zone: desired waveform at mass 6 and what each drive achieved on the chain', fontsize=12)
fig.tight_layout(); fig.savefig('waveform_deadzone.png', dpi=120)
