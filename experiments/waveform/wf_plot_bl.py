import pickle, numpy as np, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
FS = 2500.0; CH = 5
b10 = pickle.load(open('bl10.pkl', 'rb')); b80 = pickle.load(open('bl80.pkl', 'rb')); b4 = pickle.load(open('bl80_lev4.pkl', 'rb'))
cases = [('10% softer in tension, chain-made target', b10[('chain-made', 'target')], b10[('chain-made', 'linear')][0], b10[('chain-made', 'network')][0]),
         ('80% softer in tension, chain-made target, 1x level', b80[('chain-made', 'target')], b80[('chain-made', 'linear')][0], b80[('chain-made', 'network')][0]),
         ('80% softer in tension, chain-made target, 4x level', b4['tgt'], b4['linear'][0], b4['from zero'][0])]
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
fig.suptitle('Bilinear six-mass chain: desired waveform at mass 6 and what each drive achieved on the chain', fontsize=12)
fig.tight_layout(); fig.savefig('waveform_bilinear.png', dpi=130)
