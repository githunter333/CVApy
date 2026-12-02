"""The built pair option on dumbbell records at 5 kHz. Usage: pair.py RECORD CH(2|4)"""
import sys, time, pickle
sys.path.insert(0, '/Users/nhunterjr/Code/python/CVApy')
import numpy as np, scipy.io as sio, scipy.signal as sg
import sklearn.cluster
from cva_nn_run import fit_pair, decimated
import torch; torch.set_num_threads(2)
DIR = '/Users/nhunterjr/Code/shared/Nonlinear Data/Experimental_Data/nldata/dumbbell data/Data-Package-date/'
FS, N, Q = 5000., 8000, 4
NAME, CH = sys.argv[1], int(sys.argv[2])
VAR = dict(plain={}, told=dict(scale_free=0.02), untold=dict(scale_free=1e-3, level_input=False))
H = pickle.load(open('rock/harm.pkl', 'rb'))[NAME]; GR, GA = float(H['out'][0, 1]), float(H['fa'])
def bp(x, lo, hi, fs): return sg.sosfiltfilt(sg.butter(4, (lo, hi), 'bp', fs=fs, output='sos'), x, axis=0)
def zc(x, at, half, fs):
    f = []
    for c in at:
        seg = x[max(c - half, 0):c + half]; z = np.nonzero(np.diff(np.sign(seg)) > 0)[0]
        zt = z + seg[z] / (seg[z] - seg[z + 1]); f.append(fs * (len(zt) - 1) / (zt[-1] - zt[0]))
    return np.array(f)
def poles(net, J, fs):
    J = net.full_slopes(J); no = net.n_out; ny = J.shape[-1]
    shift = np.zeros((ny, ny)); shift[no:, :ny - no] = np.eye(ny - no); out = []
    for Jt in J:
        A = shift.copy(); A[:no] = Jt; lam = np.linalg.eigvals(A); lam = lam[np.imag(lam) > 0]; s = np.log(lam) * fs
        out.append((np.abs(s) / 2 / np.pi, -np.real(s) / np.abs(s)))
    return out
def follow(res, guess, tol=0.08):
    F = np.full(len(res), np.nan); Z = F.copy()
    for i, (f, z) in enumerate(res):
        k = np.argmin(np.abs(f - guess) + 1e3 * (np.abs(z) > 0.1))
        if abs(f[k] - guess) < tol * guess and abs(z[k]) < 0.1: F[i], Z[i] = f[k], z[k]
    return F, Z
D = sio.loadmat(DIR + NAME + '.mat')['FrictData']; p = int(np.abs(D[:, 0]).argmax())
Y = sg.decimate(D[:, 1:5], 4, ftype='fir', axis=0, zero_phase=True)[p // 4 + 10: p // 4 + 10 + N]
rock = lambda y: y[:, 2] - y[:, 3] if CH == 4 else y[:, 1]
axial = lambda y: y.mean(1) if CH == 4 else y[:, 0]
y = Y if CH == 4 else np.column_stack([Y.mean(1), Y[:, 2] - Y[:, 3]])
for var, kw in VAR.items():
    t0 = time.time()
    res, net, rs, ns = fit_pair(None, y, FS, verbose=False, lags=3, slow_decimate=Q, slow_lags=16, epochs=200, tune_epochs=40, steps=10,
                                transient=True, response_only=True, stride=N // 200, average=N // 10, **kw)
    td, _, yd = decimated(np.arange(N) / FS, np.zeros((N, 0)), y, Q); n = len(yd); fs2 = FS / Q
    # slow model: rocking mode
    at = np.arange(n // 20, n - n // 20, n // 200); d = bp(rock(yd), 50, 220, fs2); ref = zc(d, at, n // 20, fs2)
    Fr, Zr = follow(poles(ns, ns.averaged_slopes(None, yd, at, n // 10), fs2), GR)
    zref = -np.polyfit(td[at], np.log(np.abs(sg.hilbert(d))[at]), 1)[0] / (2 * np.pi * ref.mean())
    # first model: swing of the axial mode
    t = np.arange(N) / FS; atf = np.arange(100, 1600, 2); m = bp(axial(y), GA - 220, GA + 220, FS)
    inst = np.gradient(np.unwrap(np.angle(sg.hilbert(m)))) * FS / 2 / np.pi
    Ff, _ = follow(poles(net, net.averaged_slopes(None, y, atf, 10), FS), GA); T = t[atf]; sw = []
    for x in (Ff, inst[atf]):
        k = np.isfinite(x); B = np.column_stack([np.sin(2*np.pi*ref[:20].mean()*T[k]), np.cos(2*np.pi*ref[:20].mean()*T[k]), np.ones(k.sum()), T[k], T[k]**2])
        c = np.linalg.lstsq(B, x[k], rcond=None)[0]; sw.append(np.hypot(c[0], c[1]))
    print(f'{NAME} {CH} ch {var} {time.time()-t0:.0f} s | first model: swing {sw[0]:.1f} (measured {sw[1]:.1f}), axial found {np.isfinite(Ff).mean()*100:.0f}%, err {np.round(res["err_net"][[4,7]],2)} lin {np.round(res["err_lin"][[4,7]],2)} whole {res["whole_lin_err"]:.2f}/{res["whole_net_err"]:.2f} | slow model: rocking found {np.isfinite(Fr).mean()*100:.0f}% {np.nanmean(Fr[:10]):.2f} -> {np.nanmean(Fr[-10:]):.2f} (ref {ref[:10].mean():.2f} -> {ref[-10:].mean():.2f}) rms {np.sqrt(np.nanmean((Fr-ref)**2)):.2f}, damping {100*np.nanmean(Zr[:10]):.2f}% -> {100*np.nanmean(Zr[-10:]):.2f}% (ref {100*zref:.2f}%), err {np.round(rs["err_net"][[4,7]],2)}, whole {rs["whole_lin_err"]:.2f}/{rs["whole_net_err"]:.2f}', flush=True)
