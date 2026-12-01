import pickle, numpy as np, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
FS = 2500.0; CH = 5
r = pickle.load(open('inv.pkl', 'rb')); s = pickle.load(open('syn_half.pkl', 'rb'))
tr = r[(4.0, 'true')]; net = r[(4.0, 'network')]; low = r[(4.0, 'linear, low-level record')]
t = np.arange(len(tr['u'])) / FS; k = t < 0.25
fig, ax = plt.subplots(4, 1, figsize=(11, 13))
a = ax[0]
a.plot(t[k], tr['y'][k, CH], 'k', lw=2.5, label='desired (made by the chain at 4x level)')
a.plot(t[k], low[0]['y'][k, CH], color='tab:orange', lw=1, label=f'achieved, drive from low-level linear model, first try (error {low[0]["e"]:.0%})')
a.plot(t[k], net[0]['y'][k, CH], color='tab:blue', lw=1, ls='--', label=f'achieved, drive from network, first try (error {net[0]["e"]:.1%})')
a.set_title('Mass 6 acceleration on the cubic chain: desired and achieved'); a.set_ylabel('acceleration'); a.legend(fontsize=8)
a = ax[1]
a.plot(t[k], tr['y'][k, CH] - net[0]['y'][k, CH], color='tab:blue', lw=1, label=f'network, first try ({net[0]["e"]:.1%})')
a.plot(t[k], tr['y'][k, CH] - net[3]['y'][k, CH], color='tab:green', lw=1, label=f'network, after 3 corrections from the measured error ({net[3]["e"]:.1%}; noise 0.5%)')
a.set_ylim(*ax[0].get_ylim()); a.set_title('Error at mass 6, same scale'); a.set_ylabel('desired - achieved'); a.legend(fontsize=8)
a = ax[2]; k2 = t < 0.12
a.plot(t[k2], tr['u'][k2], 'k', lw=2.5, label='force that made the desired waveform')
a.plot(t[k2], low[0]['u'][k2], color='tab:orange', lw=1, label='force found through the low-level linear model')
a.plot(t[k2], net[0]['u'][k2], color='tab:blue', lw=1, ls='--', label='force found through the network')
a.set_title('The drive'); a.set_ylabel('force'); a.legend(fontsize=8)
a = ax[3]
a.plot(t[k], s['tgt'][k], 'k', lw=2.5, label='desired (four decaying sines, not made by the chain)')
n0, n2 = s['network'][0], s['network'][2]; l0 = s['linear, low-level record'][0]
a.plot(t[k], l0['y'][k, CH], color='tab:orange', lw=1, label=f'low-level linear model, first try (error {l0["e"]:.0%})')
a.plot(t[k], n0['y'][k, CH], color='tab:blue', lw=1, ls='--', label=f'network, first try (error {n0["e"]:.0%})')
a.plot(t[k], n2['y'][k, CH], color='tab:green', lw=1, ls=':', label=f'network, after 2 corrections (error {n2["e"]:.1%})')
a.set_title('A hand-made desired waveform at mass 6'); a.set_xlabel('time, s'); a.set_ylabel('acceleration'); a.legend(fontsize=8)
fig.tight_layout(); fig.savefig('waveform_cubic_chain.png', dpi=130)
