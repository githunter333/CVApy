"""Distances between subspaces, and the map made from them."""
import numpy as np

from cva_subspace import embed, subspace_distances, valley_ratio


def test_distances_and_map():
    rng = np.random.default_rng(0)
    E = np.eye(12)
    a, b, c = E[:, :3], E[:, :6], E[:, 6:9]
    R = np.linalg.qr(rng.standard_normal((3, 3)))[0]
    D = subspace_distances([a, a @ R, b, c])
    assert D[0, 1] < 1e-6                    # same space, another basis
    assert abs(D[0, 2] - np.sqrt(3 / 9)) < 1e-9   # 3 inside 6
    assert abs(D[0, 3] - 1.0) < 1e-9         # nothing shared
    assert np.allclose(D, D.T) and np.allclose(np.diag(D), 0)

    # two groups of slightly perturbed subspaces come out as two groups
    def near(base):
        q = base + 0.02 * rng.standard_normal(base.shape)
        return np.linalg.qr(q)[0]
    subs = [near(a) for _ in range(30)] + [near(c) for _ in range(30)]
    xy, share = embed(subspace_distances(subs))
    assert share[0] > 0.9
    x = xy[:, 0]
    assert abs(x[:30].mean() - x[30:].mean()) > 5 * max(x[:30].std(),
                                                         x[30:].std())
    assert valley_ratio(x) < 0.2
    assert valley_ratio(rng.standard_normal(600)) > 0.6
