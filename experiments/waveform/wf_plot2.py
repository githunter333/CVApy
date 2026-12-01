import pickle, numpy as np, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
FS = 2500.0; CH = 5
r = pickle.load(open('inv.pkl', 'rb')); s = pickle.load(open('syn_half.pkl', 'rb'))
L = 'linear, low-level record'
cases = [('Chain-made target, 1x level', r[(1.0, 'true')]['y'][:, CH], r[(1.0, L)][0], r[(1.0, 'network')][0]),
         ('Chain-made target, 4x level (strongly nonlinear)', r[(4.0, 'true')]['y'][:, CH], r[(4.0, L)][0], r[(4.0, 'network')][0]),
         ('Hand-made target, four decaying sines', s['tgt'], s[L][0], s['network'][0])]
t = np.arange(1250) / FS; k = t < 0.15
fig, ax = plt.subplots(3, 2, figsize=(15, 11), sharex=True)
for i, (name, des, lin, net) in enumerate(cases):
    lim = 1.15 * max(abs(des).max(), abs(lin['y'][k, CH]).max())
    for j, (row, lab, col) in enumerate([(lin, 'linear control', 'tab:orange'), (net, 'network control', 'tab:blue')]):
        a = ax[i, j]
        a.plot(t[k], des[k], 'k', lw=2.2, label='desired')
        a.plot(t[k], row['y'][k, CH], color=col, lw=1.1, label=f'achieved, {lab} (first try)')
        a.plot(t[k], des[k] - row['y'][k, CH] - 1.6 * lim, color='tab:red', lw=0.8, label='error (desired - achieved), shifted down')
        a.set_ylim(-2.6 * lim, lim); a.set_title(f'{name}: {lab}, error {row["e"]:.1%}', fontsize=10)
        a.legend(fontsize=8, loc='upper right'); a.set_ylabel('mass 6 acceleration')
for a in ax[-1]: a.set_xlabel('time, s')
fig.suptitle('Cubic six-mass chain: desired waveform at mass 6 and what each drive achieved on the chain', fontsize=12)
fig.tight_layout(); fig.savefig('waveform_compare.png', dpi=130)
