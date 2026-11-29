"""
cva_subspace.py
===============
Compare the local models of a sweep by the space they use.

Each window's model reads its state from the past block through a few
directions (the rows of its projector J, found with the input's
contribution removed). Those directions span a subspace of the past block.
Two windows use the same space when the states of one can be formed from
the states of the other; the principal angles between the two subspaces
measure how far that is from true.

    sub = window_subspaces(run, use_idx)        # one basis per window
    D = subspace_distances(sub)                 # 0 = same space, 1 = disjoint
    xy, share = embed(D)                        # map of the windows

Angles are taken in the metric of the record's own past covariance, so the
cosines are the canonical correlations between the two windows' states over
the whole record. Nothing here depends on how the states are scaled, and no
modes are tracked.

A linear system keeps one state space whatever the excitation does, so its
windows, taken whole, coincide. That holds only for the whole space of each
window. A part of it (the first few directions) does move with the
excitation even in a linear record, because which directions come first
depends on what is being excited at the time. So compare whole spaces: use
`containment` for windows of different size, and treat maps made from
windows cut to a common size with caution.
"""
from __future__ import annotations

from typing import List, Optional, Sequence

import numpy as np


def window_subspaces(run, use_idx: Optional[Sequence[int]] = None,
                     dim: Optional[int] = None) -> List[np.ndarray]:
    """Orthonormal basis (n_past, k) of the space each window's model uses.

    dim : number of directions to keep from each window, strongest first.
          None keeps as many as the window's data supports (rank_auto), up
          to the order the sweep was run at, so the dimension varies from
          window to window.
    """
    idx = range(len(run.windows)) if use_idx is None else use_idx
    nc = run.n_out * run.cfg.lags
    P = np.asarray(run.past_db, float)
    S = P.T @ P / len(P)                        # past covariance, record-wide
    w, V = np.linalg.eigh(S)
    keep = w > 1e-10 * w.max()
    half = V[:, keep] * np.sqrt(w[keep])        # S = half half^T
    out = []
    for i in idx:
        wr = run.windows[i]
        k = wr.rank if dim is None else min(dim, wr.rank)
        if dim is None and getattr(wr, 'rank_auto', 0):
            k = min(wr.rank, wr.rank_auto)
        A = half.T @ wr.Jnow[:k, :nc].T          # (n_kept, k)
        U, s, _ = np.linalg.svd(A, full_matrices=False)
        out.append(U[:, s > 1e-8 * s.max()])
    return out


def subspace_distances(sub: List[np.ndarray]) -> np.ndarray:
    """Distance between every pair of subspaces:
    sqrt((k1 + k2 - 2 sum cos^2) / (k1 + k2)), where the cosines are those
    of the principal angles. 0 when the spaces are the same, 1 when they
    share nothing; a k1-dimensional space inside a larger k2-dimensional
    one is sqrt((k2 - k1) / (k1 + k2)) away from it."""
    n = len(sub)
    k = np.array([q.shape[1] for q in sub], float)
    D = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            c2 = np.sum((sub[i].T @ sub[j]) ** 2)       # sum of cos^2
            d2 = (k[i] + k[j] - 2.0 * c2) / (k[i] + k[j])
            D[i, j] = D[j, i] = np.sqrt(max(d2, 0.0))
    return D


def embed(D: np.ndarray, n_dim: int = 3):
    """Classical scaling of a distance matrix. Returns coordinates
    (n, n_dim) and the share of the total squared distance each carries."""
    n = len(D)
    J = np.eye(n) - 1.0 / n
    B = -0.5 * J @ (D ** 2) @ J
    w, V = np.linalg.eigh(B)
    order = np.argsort(w)[::-1]
    w, V = w[order], V[:, order]
    pos = np.clip(w, 0, None)
    xy = V[:, :n_dim] * np.sqrt(pos[:n_dim])
    return xy, pos[:n_dim] / max(pos.sum(), 1e-300)


def valley_ratio(x, bins: int = 15) -> float:
    """How empty the middle of a one-dimensional spread is: the lowest
    count between the two highest peaks of its histogram, over the smaller
    of the two peaks. Near 1 for one lump, near 0 for two separate
    groups."""
    h, _ = np.histogram(x, bins=bins)
    h = np.convolve(h, np.ones(3) / 3.0, mode='same')
    peaks = [i for i in range(len(h))
             if h[i] >= h[max(i - 1, 0)] and h[i] >= h[min(i + 1, len(h) - 1)]]
    if len(peaks) < 2:
        return 1.0
    best = 1.0
    for a in range(len(peaks)):
        for b in range(a + 1, len(peaks)):
            i, j = peaks[a], peaks[b]
            if j - i < 2 or min(h[i], h[j]) < 0.05 * len(x) / bins * 3:
                continue
            best = min(best, h[i:j + 1].min() / min(h[i], h[j]))
    return float(best)


def occupied_dimension(run, share: float = 0.999) -> int:
    """Number of directions of the past block that hold `share` of its
    variance over the whole record: the size of the space the signals
    occupy, from one SVD and no model."""
    P = np.asarray(run.past_db, float)
    w = np.linalg.eigvalsh(P.T @ P / len(P))[::-1]
    return int(np.searchsorted(np.cumsum(w) / w.sum(), share) + 1)


def containment(sub: List[np.ndarray]) -> np.ndarray:
    """How far the smaller of each pair of subspaces lies inside the
    larger: sum of cos^2 of the principal angles over the smaller
    dimension. 1 = entirely inside (or the same space), 0 = nothing
    shared. Unlike a distance, this does not grow just because the two
    windows keep different numbers of directions."""
    n = len(sub)
    C = np.ones((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            c2 = np.sum((sub[i].T @ sub[j]) ** 2)
            C[i, j] = C[j, i] = c2 / min(sub[i].shape[1], sub[j].shape[1])
    return C

