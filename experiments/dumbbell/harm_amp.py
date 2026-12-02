"""Does the rocking second harmonic fall with the amplitude along each
decay (smooth joint curve) or stay a fixed share (sharp bilinear)?
Left - right on M2 at 1250 Hz, windows of 0.16 s every 0.08 s."""
import sys, pickle
import numpy as np, scipy.io as sio, scipy.signal as sg
from harm_fn import harmonics
DIR = '/Users/nhunterjr/Code/shared/Nonlinear Data/Experimental_Data/nldata/dumbbell data/Data-Package-date/'
FS, W = 1250., 200
R = 'ID1-LC1 ID1-LC2 ID1-LC3 ID1-LC5 ID2-LC1 ID3-LC1 ID4-LC1 ID5-LC1 ID6-LC1 ID7-LC1 ID8-LC1 ID9-LC1'.split()
hp = lambda x: sg.sosfiltfilt(sg.butter(4, 30, 'hp', fs=FS, output='sos'), x)
keep = {}
for name in R:
    D = sio.loadmat(DIR + name + '.mat')['FrictData']; p = int(np.abs(D[:, 0]).argmax())
    Y = D[:, 3] - D[:, 4]
    for q in (4, 4): Y = sg.decimate(Y, q, ftype='fir', zero_phase=True)
    y = hp(Y[p // 16 + 25:]); t = np.arange(len(y)) / FS
    f0 = np.fft.rfftfreq(2048, 1 / FS)[np.abs(np.fft.rfft(y[:2048] * np.hanning(2048)))[115:295].argmax() + 115]
    rows = []
    for i in range(0, len(y) - W, W // 2):
        f, a, ph, r = harmonics(y[i:i + W], t[i:i + W], f0); f0 = f
        seg, ts = y[i:i + W], t[i:i + W]; off = []     # floor: the same fit at frequencies beside the harmonic
        for m in (1.7, 1.85, 2.15, 2.3):
            B = np.column_stack([np.sin(2*np.pi*m*f*ts), np.cos(2*np.pi*m*f*ts), np.sin(2*np.pi*f*ts), np.cos(2*np.pi*f*ts), np.ones(W)])
            c = np.linalg.lstsq(B, seg, rcond=None)[0]; off.append(np.hypot(c[0], c[1]))
        floor = np.median(off)
        rows.append((t[i + W // 2], f, a[0], a[1], a[2], floor))
    A = np.array(rows); ok = (A[:, 3] > 3 * A[:, 5]) & (A[:, 0] < 4.0)
    if ok.sum() < 4:
        print(f'{name}: f0 {f0:.1f}; harmonic over the floor in {ok.sum()} windows; first rows', np.round(A[:3], 4)); continue
    A = A[ok]; a1, r2 = A[:, 2], A[:, 3] / A[:, 2]
    s, c = np.polyfit(np.log(a1), np.log(r2), 1)
    res = np.log(r2) - (s * np.log(a1) + c); n = len(a1)
    se = np.sqrt(res.var(ddof=2) / ((np.log(a1) - np.log(a1).mean()) ** 2).sum())
    keep[name] = dict(A=A, slope=s, se=se)
    print(f'{name}: {n} windows to {A[-1,0]:.2f} s; rocking {a1[0]:.3f} -> {a1[-1]:.4f} g (x{a1[0]/a1[-1]:.0f}); second harmonic {100*r2[0]:.2f}% -> {100*r2[-1]:.2f}% of fundamental; ratio goes as amplitude^{s:.2f} (+/- {se:.2f}); harmonic over floor x{np.median(A[:,3]/A[:,5]):.0f}; frequency {A[0,1]:.2f} -> {A[-1,1]:.2f} Hz')
pickle.dump(keep, open('harm_amp.pkl', 'wb'))
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(8.5, 5.5))
for i, (n, k) in enumerate(keep.items()):
    A = k['A']; ax.loglog(A[:, 2], 100 * A[:, 3] / A[:, 2], '-o', ms=3, lw=1, color=plt.cm.tab20(i), label=f'{n} (power {k["slope"]:.2f})')
x = np.array([0.09, 1.0]); ax.loglog(x, 12 * x, 'k--', lw=1, label='in proportion to amplitude (smooth curve)'); ax.loglog(x, 0 * x + 1.5, 'k:', lw=1, label='fixed share (sharp bilinear)')
ax.set_xlabel('Rocking amplitude, left − right, g'); ax.set_ylabel('Second harmonic, % of fundamental'); ax.grid(alpha=.3, which='both'); ax.legend(fontsize=7, ncol=2)
ax.set_title('Dumbbell rocking mode: second harmonic against amplitude along each decay', fontsize=10)
fig.tight_layout(); fig.savefig('harmonic_vs_amplitude.png', dpi=130)
