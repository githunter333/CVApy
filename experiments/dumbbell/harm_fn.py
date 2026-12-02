import numpy as np
from scipy.optimize import minimize_scalar
def proj(x, t, f, K=3):
    B = np.column_stack([g(2*np.pi*k*f*t) for k in range(1, K+1) for g in (np.sin, np.cos)] + [np.ones_like(t)])
    c = np.linalg.lstsq(B, x, rcond=None)[0]; r = x - B @ c
    return np.hypot(c[0:2*K:2], c[1:2*K:2]), np.arctan2(c[1:2*K:2], c[0:2*K:2]), r.std()
def harmonics(x, t, f0):
    f = minimize_scalar(lambda f: -proj(x, t, f, 1)[0][0], bounds=(f0 - 3, f0 + 3), method='bounded', options=dict(xatol=1e-3)).x
    a, ph, r = proj(x, t, f); return f, a, ph, r
