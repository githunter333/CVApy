"""
cva_nn.py
=========
A neural network fitted to one record, and the local modes read from it.

The network predicts the next response sample from the last `lags` response
samples and the input over the same span and one sample ahead:

    y(t+1) = A x(t) + net(x(t)),   x = [y(t), ..., y(t-lags+1), u(t+1), ..., u(t-lags+1)]

The first term is an ordinary linear model fitted by least squares; the
network adds what a linear model cannot give. With the network switched off
(hidden = 0) this is the single linear model, the baseline.

    m = NarxModel.fit(u, y, fs)                    # train
    err = m.free_run_error(u, y, horizons)         # prediction many steps ahead
    modes = m.local_modes(u, y, at)                # poles and shapes at samples

Local modes. At any point of the record the fitted map can be linearised:
its slope with respect to the past responses is a local linear model. Put in
companion form, that model has eigenvalues (local poles: frequency and
damping) and eigenvectors (local mode shapes at the response channels).
They change from point to point where the system is nonlinear, and are the
same everywhere for the linear baseline.

PyTorch is needed only here; nothing else in the package imports this
module.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np


def _torch():
    """PyTorch, kept to one thread. Its thread pool deadlocks in a process
    that has already run the sweep's parallel workers, and a network this
    small gains nothing from more threads.

    scikit-learn is loaded first on purpose. PyTorch and scikit-learn each
    bring a copy of the OpenMP threading library, and the process aborts in
    scikit-learn's clustering if PyTorch's copy was loaded first."""
    try:
        import sklearn.cluster  # noqa: F401
    except ImportError:
        pass
    import torch
    if torch.get_num_threads() != 1:
        torch.set_num_threads(1)
    return torch


def regressors(u, y, lags: int):
    """Regression arrays for one-step prediction.

    Row k predicts sample t+1 = k + lags from
    [y(t), y(t-1), ..., y(t-lags+1), u(t+1), u(t), ..., u(t-lags+1)].
    Returns X (n, n_out*lags + n_in*(lags+1)), Y (n, n_out) and the sample
    index of each target."""
    u = np.asarray(u, float).reshape(len(y), -1)
    y = np.asarray(y, float)
    N = len(y)
    tgt = np.arange(lags, N)
    cols = [y[tgt - 1 - k] for k in range(lags)]
    cols += [u[tgt - k] for k in range(lags + 1)]
    return np.hstack(cols), y[tgt], tgt


@dataclass
class NarxModel:
    fs: float
    lags: int
    n_out: int
    n_in: int
    x_mean: np.ndarray
    x_std: np.ndarray
    y_std: np.ndarray
    A: np.ndarray                 # (n_out, n_x) linear part, scaled units
    b: np.ndarray                 # (n_out,)
    net: object = None            # torch module or None
    history: list = None          # validation error by epoch

    # ------------------------------------------------------------------
    # fitting
    # ------------------------------------------------------------------
    @classmethod
    def fit(cls, u, y, fs: float, lags: int = 8, hidden: int = 128,
            layers: int = 3, epochs: int = 120, lr: float = 2e-3,
            batch: int = 1024, seed: int = 0, verbose: bool = False):
        """
        u, y    : training input (N,) or (N, n_in) and responses (N, n_out).
        lags    : response samples the model sees. The local linear model
                  then has lags * n_out eigenvalues.
        hidden  : width of the network; 0 gives the single linear model.

        Training is on one-step prediction only. (Adding a penalty on
        running several steps ahead was tried and made the long runs
        worse, so it is not offered.)
        """
        X, Y, _ = regressors(u, y, lags)
        y = np.asarray(y, float)
        n_out = y.shape[1]
        n_in = np.asarray(u).reshape(len(y), -1).shape[1]
        xm, xs = X.mean(0), X.std(0) + 1e-300
        ys = Y.std(0) + 1e-300
        Xs, Ys = (X - xm) / xs, Y / ys
        # linear part by least squares
        G = np.hstack([Xs, np.ones((len(Xs), 1))])
        coef = np.linalg.lstsq(G, Ys, rcond=None)[0]
        m = cls(fs=fs, lags=lags, n_out=n_out, n_in=n_in, x_mean=xm,
                x_std=xs, y_std=ys, A=coef[:-1].T.copy(), b=coef[-1].copy(),
                history=[])
        if hidden <= 0:
            return m

        torch = _torch()
        from torch import nn
        torch.manual_seed(seed)
        torch.set_default_dtype(torch.float64)
        mods, width = [], Xs.shape[1]
        for _ in range(layers):
            mods += [nn.Linear(width, hidden), nn.Tanh()]
            width = hidden
        last = nn.Linear(width, n_out)
        nn.init.zeros_(last.weight)             # start as the linear model
        nn.init.zeros_(last.bias)
        net = nn.Sequential(*mods, last)
        m.net = net

        # the network learns what the linear part leaves, in units of that
        # remainder, so a small nonlinear part is not lost in the scaling
        R = Ys - (Xs @ m.A.T + m.b)
        m._r_std = R.std(0) + 1e-300
        n = len(Xs)
        n_val = max(1, n // 10)                 # last tenth for validation
        tr = slice(0, n - n_val)
        Xt = torch.from_numpy(Xs)
        Rt = torch.from_numpy(R / m._r_std)
        opt = torch.optim.Adam(net.parameters(), lr=lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
        best, best_state = np.inf, None
        idx_all = np.arange(n - n_val)
        rng = np.random.default_rng(seed)
        for ep in range(epochs):
            net.train()
            rng.shuffle(idx_all)
            for i in range(0, len(idx_all), batch):
                j = torch.from_numpy(np.sort(idx_all[i:i + batch]))
                loss = ((net(Xt[j]) - Rt[j]) ** 2).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
            sched.step()
            net.eval()
            with torch.no_grad():
                v = float(((net(Xt[n - n_val:]) - Rt[n - n_val:]) ** 2
                           ).mean())
            m.history.append(v)
            if v < best:
                best = v
                best_state = {k: t.clone() for k, t in
                              net.state_dict().items()}
            if verbose and (ep % 10 == 0 or ep == epochs - 1):
                print(f'    epoch {ep:3d}: remainder left {v:.4f} '
                      f'(1 = the linear model)')
        net.load_state_dict(best_state)
        net.eval()
        return m

    # ------------------------------------------------------------------
    # prediction
    # ------------------------------------------------------------------
    def _forward_t(self, x):
        """Physical-unit regressors (tensor) -> next response (tensor)."""
        torch = _torch()
        xs = (x - torch.from_numpy(self.x_mean)) / torch.from_numpy(self.x_std)
        out = xs @ torch.from_numpy(self.A).T + torch.from_numpy(self.b)
        if self.net is not None:
            out = out + self.net(xs) * torch.from_numpy(self._r_std)
        return out * torch.from_numpy(self.y_std)

    def predict(self, X):
        """Next response for rows of regressors (numpy)."""
        Xs = (np.asarray(X, float) - self.x_mean) / self.x_std
        out = Xs @ self.A.T + self.b
        if self.net is not None:
            torch = _torch()
            with torch.no_grad():
                out = out + (self.net(torch.from_numpy(Xs)).numpy()
                             * self._r_std)
        return out * self.y_std

    def one_step_error(self, u, y):
        """rms one-step error over rms response, per channel."""
        X, Y, _ = regressors(u, y, self.lags)
        return np.sqrt(np.mean((self.predict(X) - Y) ** 2, axis=0)) / Y.std(0)

    def free_run(self, u, y, starts: Sequence[int], steps: int):
        """Run `steps` samples ahead from each start on the model's own
        predictions, driven by the measured input. Returns
        (n_starts, steps, n_out) predictions for samples start..start+steps-1.
        """
        L = self.lags
        y = np.asarray(y, float)
        u2 = np.asarray(u, float).reshape(len(y), -1)
        starts = np.asarray(starts)
        hist = [y[starts - 1 - k] for k in range(L)]
        out = np.empty((len(starts), steps, self.n_out))
        for s in range(steps):
            x = np.hstack(hist + [u2[starts + s - k] for k in range(L + 1)])
            pred = self.predict(x)
            pred = np.clip(pred, -1e6 * self.y_std, 1e6 * self.y_std)
            out[:, s] = pred
            hist = [pred] + hist[:-1]
        return out

    def free_run_error(self, u, y, horizons: Sequence[int],
                       every: Optional[int] = None):
        """rms error over rms response (all channels) after each horizon,
        averaged over start points spaced `every` samples apart. 1 means
        the prediction is no better than predicting zero."""
        y = np.asarray(y, float)
        H = int(max(horizons))
        every = every or max(H // 2, 1)
        starts = np.arange(self.lags, len(y) - H, every)
        P = self.free_run(u, y, starts, H)
        scale = y.std(0)
        err = []
        for h in horizons:
            e = (P[:, h - 1] - y[starts + h - 1]) / scale
            err.append(float(np.sqrt(np.mean(e ** 2))))
        return np.array(err), len(starts)

    # ------------------------------------------------------------------
    # local linear models
    # ------------------------------------------------------------------
    def local_slopes(self, u, y, at: Sequence[int]):
        """Slope of the next response with respect to the past responses at
        the given target samples: (n, n_out, n_out*lags), physical units."""
        L, n_out = self.lags, self.n_out
        y = np.asarray(y, float)
        u2 = np.asarray(u, float).reshape(len(y), -1)
        at = np.asarray(at)
        X = np.hstack([y[at - 1 - k] for k in range(L)]
                      + [u2[at - k] for k in range(L + 1)])
        ny = n_out * L
        scale = self.y_std[:, None] / self.x_std[None, :ny]
        if self.net is None:
            J = np.broadcast_to(self.A[:, :ny] * scale,
                                (len(at), n_out, ny)).copy()
            return J
        torch = _torch()
        from torch.func import jacrev, vmap
        Xs = torch.from_numpy((X - self.x_mean) / self.x_std)
        jac = vmap(jacrev(lambda x: self.net(x)))
        Jn = np.concatenate([jac(Xs[i:i + 4096]).detach().numpy()[:, :, :ny]
                             for i in range(0, len(Xs), 4096)])
        Js = self.A[None, :, :ny] + Jn * self._r_std[None, :, None]
        return Js * scale[None]

    def averaged_slopes(self, u, y, at: Sequence[int], average: int,
                        step: int = 4):
        """local_slopes averaged over `average` samples centred on each
        target sample (every `step`-th sample is used). A slope at one
        instant is the system's stiffness at that point of the vibration
        cycle; the average over a window is what a model fitted to that
        window sees."""
        at = np.asarray(at)
        lo, hi = self.lags + 1, len(y) - 1
        grid = np.arange(lo, hi + 1, step)
        J = self.local_slopes(u, y, grid)
        c = np.concatenate([np.zeros((1,) + J.shape[1:]), np.cumsum(J, 0)])
        a = np.clip(np.searchsorted(grid, at - average // 2), 0, len(grid) - 1)
        b = np.clip(np.searchsorted(grid, at + average // 2), a + 1,
                    len(grid))
        return (c[b] - c[a]) / (b - a)[:, None, None]

    def local_modes(self, u, y, at: Sequence[int], f_max: float = None,
                    zeta_max: float = 0.2, average: int = 0):
        """Local poles and mode shapes at the given target samples.

        average : 0 linearises at each sample alone. A number of samples
                  averages the slopes over that span first
                  (averaged_slopes), which is the fair comparison with a
                  model fitted to a window of that length.

        The local linear model y(t+1) = sum_k A_k y(t-k) is put in companion
        form; each eigenvalue lam with eigenvector [phi lam^(L-1), ..., phi]
        is a local pole with shape phi at the response channels.

        Returns a list (one per sample) of dicts: freq (Hz), zeta, pole,
        shape (n_modes, n_out) complex, unit length, largest component
        real; oscillatory poles only, one of each conjugate pair."""
        L, n_out = self.lags, self.n_out
        f_max = f_max or self.fs / 2
        J = (self.averaged_slopes(u, y, at, average) if average > 1
             else self.local_slopes(u, y, at))
        ny = n_out * L
        shift = np.zeros((ny, ny))
        shift[n_out:, :ny - n_out] = np.eye(ny - n_out)
        out = []
        for Jt in J:
            Ac = shift.copy()
            Ac[:n_out] = Jt
            lam, V = np.linalg.eig(Ac)
            keep = (np.imag(lam) > 0.01 * np.abs(lam)) & (np.abs(lam) > 0)
            lam, V = lam[keep], V[:, keep]
            s = np.log(lam) * self.fs
            freq = np.abs(s) / (2 * np.pi)
            zeta = -np.real(s) / (np.abs(s) + 1e-300)
            good = ((freq > 0.5) & (freq < f_max) & (zeta < zeta_max)
                    & (np.abs(lam) <= 1.0005))
            order = np.argsort(freq[good])
            phi = V[ny - n_out:, good].T[order]       # bottom block = phi
            if len(phi):
                k = np.argmax(np.abs(phi), axis=1)
                ph = phi[np.arange(len(phi)), k]
                phi = phi * (np.conj(ph) / np.abs(ph))[:, None]
                phi = phi / np.linalg.norm(phi, axis=1, keepdims=True)
            out.append(dict(freq=freq[good][order], zeta=zeta[good][order],
                            pole=lam[good][order], shape=phi))
        return out


def track(modes, ref_freq, tol: float = 0.03):
    """Follow reference frequencies through a list of local_modes results.
    Returns freq, zeta (n, n_ref) and shape (n, n_ref, n_out), NaN where no
    local pole lies within tol of the reference."""
    ref = np.asarray(ref_freq, float)
    n = len(modes)
    n_out = next((m['shape'].shape[1] for m in modes if len(m['freq'])), 1)
    F = np.full((n, len(ref)), np.nan)
    Z = np.full_like(F, np.nan)
    S = np.full((n, len(ref), n_out), np.nan + 0j)
    for i, m in enumerate(modes):
        if len(m['freq']) == 0:
            continue
        for j, r in enumerate(ref):
            d = np.abs(m['freq'] - r)
            k = int(np.argmin(d))
            if d[k] < tol * r:
                F[i, j], Z[i, j], S[i, j] = (m['freq'][k], m['zeta'][k],
                                             m['shape'][k])
    return F, Z, S
