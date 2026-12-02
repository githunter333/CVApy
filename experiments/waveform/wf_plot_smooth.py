"""Run-alone error by level: three forms of the network on the smooth joint
and on the smooth joint with hysteresis."""
import pickle, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True); lev = (0.1, 0.3, 1, 4); x = np.arange(4); w = 0.2
names = dict(plain='plain network', told='scale-free, told the level', untold='scale-free, not told the level')
for a, (s, title) in zip(ax, (('smooth', 'Smooth joint, 80% softer in tension'), ('hyst', 'The same joint with hysteresis'))):
    for i, f in enumerate(names):
        al = pickle.load(open(f'sm_{s}_{f}.pkl', 'rb'))['alone']
        if i == 0: a.bar(x - 1.5 * w, [100 * np.mean([e[0] for e in al[l]]) for l in lev], w, color='0.6', label='linear model, same record')
        a.bar(x + (i - 0.5) * w, [100 * np.mean([e[1] for e in al[l]]) for l in lev], w, label=names[f])
    a.set_xticks(x); a.set_xticklabels([f'{l}×' for l in lev]); a.set_xlabel('Burst level'); a.set_title(title, fontsize=10); a.grid(axis='y', alpha=.3)
ax[0].set_ylabel('Error run alone over 0.5 s, % (mean of two bursts)'); ax[0].legend(fontsize=8)
fig.tight_layout(); fig.savefig('waveform_smooth_joint.png', dpi=130)
