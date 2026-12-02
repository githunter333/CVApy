"""Six-mass chain with a cubic spring at the joint, driven by any force.

The chain of cva_sim (unit masses, force on mass 1, six accelerations out),
with the spring between masses 4 and 5 given a hardening cubic term. Each
sample's force is held; the sample is advanced in `substeps` exact linear
steps with the cubic force held over each.
"""
import numpy as np
from scipy.linalg import expm

from cva_sim import N_DOF, JOINT, chain_matrices

FS = 2500.0
ZETA_REF = 0.02          # at 300 Hz, rising in proportion to frequency
D_REF = 1.0e-7           # joint stretch (rms) under unit random force, about
ALPHA = 0.10             # cubic force / linear force at a stretch of D_REF


def _system(substeps):
    K = chain_matrices(0.0)
    k0 = K[0, 0] / 2
    beta = 2.0 * ZETA_REF / (2 * np.pi * 300.0)
    b = np.zeros(N_DOF); b[0] = 1.0
    g = np.zeros(N_DOF); g[JOINT[0]] = 1.0; g[JOINT[1]] = -1.0
    n = 2 * N_DOF
    A = np.zeros((n + 2, n + 2))
    A[:N_DOF, N_DOF:n] = np.eye(N_DOF)
    A[N_DOF:n, :N_DOF] = -K
    A[N_DOF:n, N_DOF:n] = -beta * K
    A[N_DOF:n, n] = b
    A[N_DOF:n, n + 1] = g
    E = expm(A / FS / substeps)
    return K, beta, b, g, k0, E[:n, :n].copy(), E[:n, n].copy(), E[:n, n + 1].copy()


def simulate(u, cubic=ALPHA, substeps=20, noise=0.0, seed=0, d_ref=D_REF,
             softness=0.0, gap=0.0, smooth=0.0, hyst=0.0,
             slip=(0.1e-7, 4e-7), n_slip=8):
    """Accelerations (N, 6) and joint stretch (N,) for force u (N,), from rest.

    softness : fraction by which the joint spring is softer in tension
               (stretch > 0) than in compression; the bilinear joint.
    gap      : dead zone; the joint spring gives no force while the stretch
               is within +/- gap, and acts on the excess beyond it. The
               damper across the joint stays.
    smooth   : with softness, the stretch over which the stiffness passes
               from its compression to its tension value (a logistic
               step in stiffness); 0 is the sharp bilinear joint. Far
               below this stretch the joint is nearly linear.
    hyst     : hysteresis: n_slip springs in parallel, each in series with
               a slider (an Iwan model), together hyst * the joint
               stiffness while none slips. The sliders give way at
               stretches spread between slip[0] and slip[1], so the joint
               softens and loses energy each cycle as the motion grows."""
    K, beta, b, g, k0, Ad, Bu, Bg = _system(substeps)
    k3 = cubic * k0 / d_ref ** 2
    ks = softness * k0
    ja, jb = JOINT
    kj = hyst * k0 / n_slip
    dj = np.geomspace(slip[0], slip[1], n_slip)
    z = np.zeros(n_slip)
    ln2 = np.log(2.0)

    def joint(d):
        f = k3 * d * d * d - k0 * min(max(d, -gap), gap)
        if smooth:
            f -= ks * smooth * (np.logaddexp(0.0, d / smooth) - ln2)
        else:
            f -= ks * max(d, 0.0)
        return f
    u = np.asarray(u, float)
    N = len(u)
    x = np.zeros(2 * N_DOF)
    acc = np.zeros((N, N_DOF))
    stretch = np.zeros(N)
    for i in range(N):
        d = x[jb] - x[ja]
        fn = joint(d) + kj * z.sum()
        stretch[i] = d
        acc[i] = b * u[i] - K @ x[:N_DOF] - beta * (K @ x[N_DOF:]) + g * fn
        ui = u[i]
        for _ in range(substeps):
            dn = x[jb] - x[ja]
            if hyst:
                z = np.clip(z + (dn - d), -dj, dj)
            d = dn
            x = Ad @ x + Bu * ui + Bg * (joint(d) + kj * z.sum())
    if noise:
        rng = np.random.default_rng(seed)
        acc = acc + noise * acc.std(axis=0) * rng.standard_normal(acc.shape)
    return acc, stretch


def training_force(duration=60.0, seed=1):
    """Random force whose level changes every half second (0 to 1.5, with
    some silent stretches so free decays are seen)."""
    rng = np.random.default_rng(seed)
    N = int(duration * FS)
    blk = int(0.5 * FS)
    lev = rng.uniform(0.1, 1.5, N // blk + 1)
    lev[rng.random(len(lev)) < 0.15] = 0.0
    env = np.repeat(lev, blk)[:N]
    return env * rng.standard_normal(N)


def burst(level=1.0, seed=7, n=1250, on=0.06, band=(60.0, 800.0)):
    """A short burst of band-limited random force, then nothing."""
    from scipy.signal import butter, sosfiltfilt
    rng = np.random.default_rng(seed)
    m = int(on * FS)
    w = rng.standard_normal(4 * m)
    sos = butter(4, band, btype='band', fs=FS, output='sos')
    w = sosfiltfilt(sos, w)[m:2 * m] * np.hanning(m)
    u = np.zeros(n)
    u[20:20 + m] = w / np.abs(w).max()
    return level * u
