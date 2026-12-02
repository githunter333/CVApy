"""Rocking channel (left - right on M2) decimated to 1250 Hz, fitted alone
with 4, 8 and 16 lags. Usage: sf_dec.py RECORD
Plain network, scale-free told the level, scale-free not told."""
import sys, time, pickle
sys.path.insert(0, '/Users/nhunterjr/Code/python/CVApy')
import numpy as np, scipy.io as sio, scipy.signal as sg
import sklearn.cluster
from cva_nn_run import fit_and_linearise
from harm_fn import harmonics
import torch; torch.set_num_threads(2)
DIR = '/Users/nhunterjr/Code/shared/Nonlinear Data/Experimental_Data/nldata/dumbbell data/Data-Package-date/'
FS, N = 1250., 2000
NAME = sys.argv[1]
GR = float(pickle.load(open('rock/harm.pkl', 'rb'))[NAME]['out'][0, 1])
def bp(x, lo, hi): return sg.sosfiltfilt(sg.butter(4, (lo, hi), 'bp', fs=FS, output='sos'), x, axis=0)
def zc(x, at, half):
    f = []
    for c in at:
        seg = x[max(c - half, 0):c + half]; z = np.nonzero(np.diff(np.sign(seg)) > 0)[0]
        zt = z + seg[z] / (seg[z] - seg[z + 1]); f.append(FS * (len(zt) - 1) / (zt[-1] - zt[0]))
    return np.array(f)
def poles(net, J):
    J = net.full_slopes(J); no = net.n_out; ny = J.shape[-1]
    shift = np.zeros((ny, ny)); shift[no:, :ny - no] = np.eye(ny - no); out = []
    for Jt in J:
        A = shift.copy(); A[:no] = Jt; lam = np.linalg.eigvals(A); lam = lam[np.imag(lam) > 0]; s = np.log(lam) * FS
        out.append((np.abs(s) / 2 / np.pi, -np.real(s) / np.abs(s)))
    return out
def follow(res, guess, tol=0.08):
    F = np.full(len(res), np.nan); Z = F.copy()
    for i, (f, z) in enumerate(res):
        k = np.argmin(np.abs(f - guess) + 1e3 * (np.abs(z) > 0.1))
        if abs(f[k] - guess) < tol * guess and abs(z[k]) < 0.1: F[i], Z[i] = f[k], z[k]
    return F, Z
D = sio.loadmat(DIR + NAME + '.mat')['FrictData']; p = int(np.abs(D[:, 0]).argmax())
Y = D[:, 3] - D[:, 4]
for q in (4, 4): Y = sg.decimate(Y, q, ftype='fir', zero_phase=True)
i0 = p // 16 + int(0.02 * FS); y = Y[i0:i0 + N][:, None]; assert len(y) == N
t = np.arange(N) / FS; at = np.arange(N // 20, N - N // 20, N // 200)
d = bp(y[:, 0], 50, 220); ref = zc(d, at, N // 20); env = np.abs(sg.hilbert(d))
zref = -np.polyfit(t[at], np.log(env[at]), 1)[0] / (2 * np.pi * ref.mean())
W = slice(125, 500)                      # 0.1 to 0.4 s, for the harmonics
hp = lambda x: sg.sosfiltfilt(sg.butter(4, 30, 'hp', fs=FS, output='sos'), x)
_, a, _, _ = harmonics(hp(y[:, 0])[W], t[W], ref[:20].mean())
keep = dict(t=t, at=at, ref=ref, zref=zref, y=y, h_meas=a / a[0], fits={})
VAR = dict(plain={}, told=dict(scale_free=0.02), untold=dict(scale_free=1e-3, level_input=False))
lags = 16
for var, kw in VAR.items():
    t0 = time.time()
    res, net = fit_and_linearise(None, y, FS, verbose=False, lags=lags, epochs=200, tune_epochs=40, steps=10,
                                 transient=True, response_only=True, stride=N // 200, average=N // 10, **kw)
    Fr, Zr = follow(poles(net, net.averaged_slopes(None, y, at, N // 10)), GR)
    out = dict(Fr=Fr, Zr=Zr, H=res['horizons'], err_lin=res['err_lin'], err_net=res['err_net'],
               whole=(float(res['whole_lin_err']), float(res['whole_net_err'])))
    for key in ('whole_net', 'whole_lin'):
        w = np.asarray(res[key])[:, 0]; out[key] = w
        m = y[-len(w):, 0]; out['part_' + key] = [float(np.sqrt(np.mean((w[a] - m[a]) ** 2)) / m[a].std()) for a in np.array_split(np.arange(len(w)), 4)]
        pad = N - len(w); tw = t[pad:][W]; seg = w[W]
        try:
            _, b, _, _ = harmonics(hp(w)[W], tw, ref[:20].mean()); out['h_' + key] = b / b[0]
        except Exception as e: out['h_' + key] = np.full(3, np.nan)
    keep['fits'][var] = out
    rms = np.sqrt(np.nanmean((Fr - ref) ** 2))
    print(f'{NAME} | {var} {time.time()-t0:.0f} s | found {np.isfinite(Fr).mean()*100:.0f}% {np.nanmean(Fr[:10]):.2f} -> {np.nanmean(Fr[-10:]):.2f} (ref {ref[:10].mean():.2f} -> {ref[-10:].mean():.2f}) rms {rms:.2f} | damping {100*np.nanmean(Zr[:10]):.2f}% -> {100*np.nanmean(Zr[-10:]):.2f}% (ref {100*zref:.2f}%) | err net {np.round(res["err_net"],3)} lin {np.round(res["err_lin"],3)} | whole {out["whole"][0]:.2f}/{out["whole"][1]:.2f} | 2nd,3rd harm meas {np.round(100*keep["h_meas"][1:],2)} net {np.round(100*out["h_whole_net"][1:],2)} lin {np.round(100*out["h_whole_lin"][1:],2)} | free run error by quarter: net {np.round(out["part_whole_net"],2)} lin {np.round(out["part_whole_lin"],2)}', flush=True)
pickle.dump(keep, open(f'rock/sf_{NAME}.pkl', 'wb'))
