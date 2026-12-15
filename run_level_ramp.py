"""
run_level_ramp.py
=================
Prototype of two multi-shaker control problems, on a simulated article
with two drives and four controls and a hardening joint
(cva_sim.MimoChain: four masses, force on masses 1 and 4, acceleration at
all four, cubic spring between masses 2 and 3). At -12 dB the joint barely
acts (the response is 3.5% off linear); at 0 dB it is 40% off.

ramp      The level ramp. System identification is a random run at -12 dB.
          The reference is a random waveform made at 0 dB by a hidden
          drive, scaled to -12, -9, -6, -3 and 0 dB as a controller scales
          its reference. Control is at the two drive points (square, so
          every level can be reached, by a drive that does not scale with
          the level); all four accelerations are measured and used to
          train. At each level the drive is set once from the model (the
          first run, which the article sees before any correction), then
          corrected four times on the "real" system. Three controllers:
            FRF + TWR       the linear FRF from identification; the last
                            level's drive carried up by +3 dB, then TWR
                            corrections u += 0.7 H+ e
            fixed network   network trained on the identification only;
                            each level's first drive solved through it
                            (cva_inverse.solve_drive) from the carried-up
                            drive, and each correction solved through it
                            for the target less what the network got wrong
                            on the run (its free run against the
                            measurement)
            learning network  the same, but the network is fine-tuned on
                            every run's data as the test goes
                            (cva_ramp.update_network), the FRF from
                            identification kept as its linear part; and
                            each level's first drive also allows for the
                            network's error on the last run, carried up
                            3 dB
          The network's own error on each run is recorded: it is the
          warning that the next step is beyond what the model knows.

bestfit   More controls than drives (2 drives, 4 controls), at 0 dB.
          random    target: flat ASD 2-16 Hz on all four controls,
                    uncorrelated. Compared: the pseudo-inverse of the full
                    CPSD; the ASD-only fit with free cross terms
                    (cva_ramp.asd_drive); the same with controls 1 and 3
                    weighted 3:1, each run open loop and then with three
                    closed-loop ASD corrections on the nonlinear system.
          transient a field event: a 1.5 s random burst with a third force
                    at mass 2, where the lab has no shaker. Its four
                    accelerations are the target, out of reach of the
                    two lab drives.
                    Controls 1 and 3 weighted 1, controls 2 and 4 weighted
                    0.3; the main pulse (1-3.5 s) weighted 1, the ringing
                    after it 0.1. Compared: the FRF pseudo-inverse,
                    unweighted and channel-weighted; the linear model and
                    the network solved in the time domain with both
                    weights; the network after one correction
                    (cva_ramp.bestfit_iterate).

Measurements carry 1% noise; errors are scored against the noise-free
response.

    python run_level_ramp.py                 # both studies, then plots
    python run_level_ramp.py ramp            # one study, then plots
    python run_level_ramp.py plot            # plots from saved runs
    python run_level_ramp.py --quick ramp    # short, smoke test

Writes to results/level_ramp/ (results/level_ramp_quick/ with --quick):
    ramp_error.png     error of every run through the ramp, per controller
    ramp_model_error.png  the network's own error on each level's first
                       run (the warning), and the control error
    ramp_time.png      first run at 0 dB, each controller
    bestfit_asd.png    random: control ASDs against the target
    bestfit_time.png   transient: control waveforms against the target
    tables.txt         the numbers
"""
import copy
import pickle
import sys
import time
from pathlib import Path

import numpy as np

OUT = Path(__file__).parent / 'results' / 'level_ramp'
QUICK = False

FS = 64.0
BETA = 5.25e7            # joint cubic force 18% of its linear force at 0 dB
BAND = (1.5, 18.0)       # drive band, Hz (modes 3.9, 7.4, 10.2, 12.0 Hz)
LEVELS = [-12, -9, -6, -3, 0]
SYSID_N, TARGET_N = 8192, 2048
NOISE = 0.01
RAMP_CONTROLS = (0, 3)    # control at the drive points: square
CORRECTIONS = 4
TWR_GAIN = 0.7
FIT = dict(lags=8, hidden=64, epochs=60, steps=5, tune_epochs=10)
UPDATE = dict(epochs=30, steps=5, tune_epochs=8)
SOLVE = dict(window=150, iters=300, optimizer='lbfgs')
SOLVE_CORR = dict(window=150, iters=100, optimizer='lbfgs')
RANDOM_N = 8192
ASD_BAND = (2.0, 16.0)
ASD_WEIGHTS = [3.0, 1.0, 3.0, 1.0]
ASD_CORR = 3
TR_N = 512
TR_MAIN = (1.0, 3.5)
TR_CH_W = [1.0, 0.3, 1.0, 0.3]
TR_TIME_W = 0.1
TR_REG = 1e-3           # drive size penalty in the time-domain solves
TR_BURST = 1.5          # s, the field burst
TR_FORCE = 1.6          # its rms force over the burst, each of 3 forces


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def system():
    from cva_sim import MimoChain
    return MimoChain(fs=FS, beta=BETA)


def band_noise(N, seed):
    """Two independent band-limited random drives, unit rms each."""
    from scipy.signal import butter, sosfiltfilt
    sos = butter(6, BAND, btype='band', fs=FS, output='sos')
    u = sosfiltfilt(sos, np.random.default_rng(seed).standard_normal((N, 2)),
                    axis=0)
    return u / u.std(0)


def taper(n, ramp):
    w = np.ones(n)
    r = 0.5 * (1 - np.cos(np.pi * np.arange(ramp) / ramp))
    w[:ramp] = r
    w[n - ramp:] = r[::-1]
    return w


def noisy(a, rng):
    return a + NOISE * a.std(0) * rng.standard_normal(a.shape)


def nrmse(target, y):
    return np.sqrt(((y - target) ** 2).mean(0)) / target.std(0)


def asd_db(target, y):
    """rms over the drive band of each control's Welch ASD error, dB."""
    from scipy.signal import welch
    f, Pt = welch(target, FS, nperseg=256, axis=0)
    _, Py = welch(y, FS, nperseg=256, axis=0)
    m = (f >= BAND[0] + 1) & (f <= BAND[1] - 2)
    return np.sqrt(np.mean((10 * np.log10(Py[m] / Pt[m])) ** 2, axis=0))


def fit_kw():
    kw = dict(FIT)
    if QUICK:
        kw.update(epochs=8, tune_epochs=2, hidden=32)
    return kw


def solve_kw(corr=False):
    kw = dict(SOLVE_CORR if corr else SOLVE)
    if QUICK:
        kw['iters'] = 20
    return kw


def save(name, d):
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / f'case_{name}.pkl', 'wb') as fh:
        pickle.dump(d, fh)


def load(name):
    p = OUT / f'case_{name}.pkl'
    if not p.exists():
        return None
    with open(p, 'rb') as fh:
        return pickle.load(fh)


# ---------------------------------------------------------------------------
# study 1: the level ramp
# ---------------------------------------------------------------------------
def case_ramp():
    from cva_inverse import frf_drive, narx_frf, solve_drive
    from cva_ramp import update_network
    from cva_replicate import fit_levels, free_run_record
    sysm = system()
    rng = np.random.default_rng(7)

    def measure(u):
        y = sysm.run(u)
        return y, noisy(y, rng)

    g = lambda L: 10 ** (L / 20)                      # noqa: E731
    ctl = np.zeros(4)
    ctl[list(RAMP_CONTROLS)] = 1.0
    c = list(RAMP_CONTROLS)
    log('ramp: system identification at -12 dB')
    n_id = 2048 if QUICK else SYSID_N
    u_id = g(-12) * band_noise(n_id, 1)
    y_id = measure(u_id)[1]
    sysid = (noisy(u_id, rng), y_id)
    lin = fit_levels([sysid], FS, lags=FIT['lags'], hidden=0)
    H = lambda f: narx_frf(lin, f)                     # noqa: E731
    log('ramp: training the network on the identification')
    net0 = fit_levels([sysid], FS, **fit_kw())
    nets = dict(fixed=net0, learn=copy.deepcopy(net0))
    data = [sysid]

    # the reference: a random target at 0 dB, made by a hidden drive (so it
    # can be reached), scaled to each level as a controller scales its
    # reference. With two drives and two controls every level can be
    # reached, by a drive that does not scale with the level.
    n_t = 512 if QUICK else TARGET_N
    u_hidden = band_noise(n_t, 9) * taper(n_t, 64)[:, None]
    ref = sysm.run(u_hidden)

    res = {k: dict(err=[], asd=[], peak=[], drive_rms=[], model_err=[],
                   first=None, final=None) for k in ('frf', 'fixed', 'learn')}
    prev = dict(frf=None, fixed=None, learn=None)
    last = dict(fixed=None, learn=None)          # (u, measured y) last run
    for L in LEVELS:
        tgt = g(L) * ref
        w_t = ctl / tgt.std(0)
        for k in ('frf', 'fixed', 'learn'):
            r = res[k]
            log(f'ramp {L:+d} dB, {k}: first drive')
            start = (frf_drive(H, None, FS, tgt, weights=w_t)
                     if prev[k] is None else prev[k] * g(3))
            if k == 'frf':
                u = start
            else:
                net = nets[k]
                goal = tgt
                if k == 'learn' and last[k] is not None:
                    # what the network got wrong on the last run, carried
                    # up 3 dB with the level
                    ul, yl = last[k]
                    goal = tgt - g(3) * (yl - free_run_record(net, ul, yl))
                u = solve_drive(net, goal, u_init=start, fs=FS, weights=w_t,
                                **solve_kw()).u
            errs, asds, merr = [], [], []
            for run in range(CORRECTIONS + 1):
                y, ym = measure(u)
                errs.append(nrmse(tgt[:, c], y[:, c]))
                asds.append(asd_db(tgt[:, c], y[:, c]))
                if k != 'frf':
                    p = free_run_record(nets[k], u, ym)
                    merr.append(nrmse(ym, p).mean())
                if run == 0:
                    r['peak'].append(np.abs(y[:, c]).max(0)
                                     / np.abs(tgt[:, c]).max(0))
                    r['drive_rms'].append(u.std(0))
                    if L == LEVELS[-1]:
                        r['first'] = y
                log(f'ramp {L:+d} dB, {k}, run {run}: nrmse '
                    f'{errs[-1].mean():.2%}'
                    + (f', model error {merr[-1]:.1%}' if merr else ''))
                if k == 'learn':
                    data.append((noisy(u, rng), ym))
                    kw = dict(UPDATE)
                    if QUICK:
                        kw.update(epochs=3, tune_epochs=1)
                    update_network(nets[k], data, **kw)
                if k != 'frf':
                    last[k] = (u, ym)
                if run == CORRECTIONS:
                    break
                if k == 'frf':
                    u = u + TWR_GAIN * frf_drive(H, None, FS, tgt - ym,
                                                 weights=w_t)
                else:
                    # correct by what the model got wrong on this run
                    p = free_run_record(nets[k], u, ym)
                    u = solve_drive(nets[k], tgt - (ym - p), u_init=u,
                                    fs=FS, weights=w_t,
                                    **solve_kw(corr=True)).u
            if L == LEVELS[-1]:
                r['final'] = y
            r['err'].append(np.array(errs))
            r['asd'].append(np.array(asds))
            r['model_err'].append(np.array(merr))
            prev[k] = u
    save('ramp', dict(levels=LEVELS, res=res, ref=ref, fs=FS,
                      controls=c, corrections=CORRECTIONS))


# ---------------------------------------------------------------------------
# study 2: more controls than drives
# ---------------------------------------------------------------------------
def case_bestfit():
    from cva_inverse import frf_drive, narx_frf, solve_drive
    from cva_ramp import (asd_drive, bestfit_iterate, cpsd_drive, realize,
                          reachable_waveform, response_cpsd)
    from cva_replicate import fit_levels, free_run_record
    from scipy.ndimage import uniform_filter1d
    from scipy.signal import welch
    sysm = system()
    rng = np.random.default_rng(11)
    log('bestfit: identification at -12 dB, and random runs at the ramp '
        'levels (the data a ramp collects)')
    n_id = 2048 if QUICK else SYSID_N
    recs = []
    for i, L in enumerate([-12, -6, -3, 0]):
        u = 10 ** (L / 20) * band_noise(n_id, 20 + i)
        recs.append((noisy(u, rng), noisy(sysm.run(u), rng)))
    lin = fit_levels(recs[:1], FS, lags=FIT['lags'], hidden=0)
    H = lambda f: narx_frf(lin, f)                     # noqa: E731
    out = dict(fs=FS)

    # -- random -------------------------------------------------------------
    N = 2048 if QUICK else RANDOM_N
    f = np.fft.rfftfreq(N, 1.0 / FS)
    Hf = H(f)
    inb = (f >= ASD_BAND[0]) & (f <= ASD_BAND[1])
    asd = np.zeros((len(f), 4))
    asd[inb] = 1.0
    Syy = np.zeros((len(f), 4, 4), complex)
    Syy[:, range(4), range(4)] = asd
    log('bestfit random: drive CPSDs (pinv of full CPSD, ASD fit, '
        'weighted ASD fit)')
    S = dict(cpsd=cpsd_drive(Hf, Syy), asd=asd_drive(Hf, asd),
             asd_w=asd_drive(Hf, asd, weights=ASD_WEIGHTS))
    # scale the target so the ASD fit needs about unit rms drives (0 dB)
    var = np.real(np.einsum('fii->f', S['asd'])).sum() * (f[1] - f[0]) / 2
    c = 1.0 / var
    asd *= c
    for k in S:
        S[k] = S[k] * c
    pred = {k: np.real(np.einsum('fii->fi', response_cpsd(Hf, v)))
            for k, v in S.items()}

    def welch_asd(u):
        y = sysm.run(u)
        fw, P = welch(y, FS, nperseg=256, axis=0)
        return fw, P

    random = dict(f=f, asd=asd, pred=pred, meas={}, iters={})
    for k, wts in (('cpsd', None), ('asd', None), ('asd_w', ASD_WEIGHTS)):
        goal = asd.copy()
        Su = S[k]
        hist = []
        for it in range(ASD_CORR + 1 if k != 'cpsd' else 1):
            u = realize(Su, FS, N, seed=40 + it)
            fw, P = welch_asd(u)
            hist.append(P)
            log(f'bestfit random {k}, run {it}: drive rms '
                f'{np.round(u.std(0), 2)}')
            if k == 'cpsd' or it == ASD_CORR:
                break
            # closed loop on the ASDs, correcting what the linear model got
            # wrong (measured over predicted), not the shortfall from the
            # target: the part out of reach of two drives is already in
            # the prediction, and chasing it only moves error between
            # controls
            Pm = np.stack([np.interp(f, fw, P[:, i]) for i in range(4)], 1)
            pr = np.real(np.einsum('fii->fi', response_cpsd(Hf, Su)))
            # the prediction smoothed to the Welch resolution, to compare
            pr = uniform_filter1d(pr, int(round((fw[1] - fw[0])
                                                / (f[1] - f[0]))), axis=0)
            miss = np.where(asd > 0, pr / np.maximum(Pm, 1e-300), 1.0)
            goal = goal * miss ** 0.7
            Su = asd_drive(Hf, goal, weights=wts, start=Su)
        random['meas'][k] = fw
        random['iters'][k] = hist
    out['random'] = random

    # -- transient ----------------------------------------------------------
    n = TR_N
    t = np.arange(n) / FS
    # the 'field' event: a burst with a third force, at mass 2, where the
    # lab has no shaker; the four measured accelerations are the target
    from cva_sim import MimoChain
    field = MimoChain(fs=FS, beta=BETA, drives=(0, 1, 3))
    rngb = np.random.default_rng(31)
    from scipy.signal import butter, sosfiltfilt
    sos = butter(6, BAND, btype='band', fs=FS, output='sos')
    uf = sosfiltfilt(sos, rngb.standard_normal((n, 3)), axis=0)
    win = np.zeros(n)
    i0, i1 = int(TR_MAIN[0] * FS), int((TR_MAIN[0] + TR_BURST) * FS)
    win[i0:i1] = np.hanning(i1 - i0)
    uf = uf / uf[i0:i1].std(0) * win[:, None] * TR_FORCE
    tgt = field.run(uf)
    tw = np.where((t >= TR_MAIN[0]) & (t <= TR_MAIN[1]), 1.0, TR_TIME_W)
    chw = np.asarray(TR_CH_W)
    log('bestfit transient: linear reachable part of the target')
    reach_eq, _ = reachable_waveform(H, FS, tgt)
    reach_w, _ = reachable_waveform(H, FS, tgt,
                                    weights=chw / tgt.std(0))
    log('bestfit transient: training the network on the ramp data')
    net = fit_levels(recs, FS, **fit_kw())
    drives = {}
    drives['frf'] = frf_drive(H, None, FS, tgt)
    drives['frf_w'] = frf_drive(H, None, FS, tgt, weights=chw / tgt.std(0))
    sk = solve_kw()
    # force limit at the largest trained drive, so the network is not
    # asked about drives it has never seen (and cannot buy a better fit
    # with a drive far beyond what the field event needed)
    u_lim = max(np.abs(u).max() for u, _ in recs)
    sk.update(window=n - lin.reach, iters=60 if QUICK else 300,
              u_limit=u_lim, reg=TR_REG)
    wts = chw / tgt.std(0)
    log('bestfit transient: weighted time-domain solve, linear model')
    drives['lin_tw'] = solve_drive(lin, tgt, u_init=drives['frf_w'], fs=FS,
                                   weights=wts, time_weights=tw, **sk).u
    log('bestfit transient: weighted time-domain solve, network')
    drives['net_tw'] = solve_drive(net, tgt, u_init=drives['lin_tw'], fs=FS,
                                   weights=wts, time_weights=tw, **sk).u
    log('bestfit transient: one correction on the system')
    h = bestfit_iterate(sysm.run, net, tgt, drives['net_tw'], runs=1,
                        weights=wts, time_weights=tw, fs=FS, verbose=True,
                        **dict(sk, iters=max(sk['iters'] // 2, 10)))
    drives['net_corr'] = h.drives[-1]
    resp = {k: sysm.run(u) for k, u in drives.items()}
    pred = dict(lin_tw=free_run_record(lin, drives['lin_tw'], tgt),
                net_tw=free_run_record(net, drives['net_tw'], tgt))
    out['transient'] = dict(t=t, target=tgt, tw=tw, chw=chw,
                            reach_eq=reach_eq, reach_w=reach_w,
                            drives=drives, resp=resp, pred=pred)
    save('bestfit', out)


# ---------------------------------------------------------------------------
# study 3: random through the network, ASDs only, cross terms free
# ---------------------------------------------------------------------------
NET_RAND = dict(iters=200, lr=0.02, frames=64)
NET_RAND_CORR = dict(iters=80, lr=0.01, frames=64)
NET_RAND_RUNS = 2


def case_netrandom():
    """Random with 2 drives and 4 controls, only the 4 ASDs specified (flat
    2-16 Hz), at 0 dB on the nonlinear system. The drive CPSD is solved
    through the FRF + network model (cva_ramp.network_asd_drive) from three
    starts for the cross terms:
      uncorrelated  flat uncorrelated drives: the algorithm sets the cross
                    terms itself
      buzz          Rattlesnake's buzz method: the ASDs with the coherence
                    and phase the system shows under flat random, then the
                    pseudo-inverse
      ASD fit       the linear optimal fit of the ASDs with free cross terms
                    (cva_ramp.asd_drive)
    Each start is also run as it is (open loop). Then two closed-loop runs
    correct the network solution by what the network got wrong (measured
    over predicted ASD)."""
    from cva_inverse import narx_frf
    from cva_ramp import (asd_drive, buzz_cpsd, cpsd_drive, interp_cpsd,
                          network_asd, network_asd_drive, realize,
                          response_cpsd)
    from cva_replicate import fit_levels
    from scipy.signal import welch
    sysm = system()
    rng = np.random.default_rng(11)
    n_id = 2048 if QUICK else SYSID_N
    log('netrandom: identification at -12 dB and random runs at -6, -3, '
        '0 dB (the data a ramp collects)')
    recs = []
    for i, L in enumerate([-12, -6, -3, 0]):
        u = 10 ** (L / 20) * band_noise(n_id, 20 + i)
        recs.append((noisy(u, rng), noisy(sysm.run(u), rng)))
    lin = fit_levels(recs[:1], FS, lags=FIT['lags'], hidden=0)
    log('netrandom: training the FRF + network model')
    net = fit_levels(recs, FS, **fit_kw())
    u_rms = max(float(np.asarray(u).std(0).max()) for u, _ in recs)

    N = 2048 if QUICK else RANDOM_N
    f = np.fft.rfftfreq(N, 1.0 / FS)
    Hf = narx_frf(lin, f)
    inb = (f >= ASD_BAND[0]) & (f <= ASD_BAND[1])
    asd = np.zeros((len(f), 4))
    asd[inb] = 1.0
    S_fit = asd_drive(Hf, asd)
    c = 1.0 / (np.real(np.einsum('fii->f', S_fit)).sum() * (f[1] - f[0])
               / 2)
    asd *= c
    S_fit *= c
    # buzz: the response CPSD to flat uncorrelated drives
    buzz = response_cpsd(Hf, np.broadcast_to(np.eye(2), (len(f), 2, 2))
                         .astype(complex))
    S_buzz = cpsd_drive(Hf, buzz_cpsd(buzz, asd) * inb[:, None, None])
    tr_fit = np.real(np.einsum('fii->f', S_fit)).sum()
    S_unc = np.zeros_like(S_fit)
    S_unc[inb] = np.eye(2) * tr_fit / (2 * inb.sum())
    starts = dict(uncorrelated=S_unc, buzz=S_buzz, asd_fit=S_fit)

    def afn(ff):
        on = (ff >= ASD_BAND[0]) & (ff <= ASD_BAND[1])
        return np.where(on[:, None], c, 0.0) * np.ones((1, 4))

    def run_true(S, fS, seed):
        u = realize(interp_cpsd(S, fS, f), FS, N, seed=seed)
        fw, P = welch(sysm.run(u), FS, nperseg=256, axis=0)
        return fw, P, u.std(0)

    def score(fw, P):
        m = (fw >= ASD_BAND[0] + 0.5) & (fw <= ASD_BAND[1] - 0.5)
        db = 10 * np.log10(P[m] / c)
        return np.sqrt((db ** 2).mean(0)), float((np.abs(db) <= 3).mean())

    kw0, kw1 = dict(NET_RAND), dict(NET_RAND_CORR)
    if QUICK:
        kw0['iters'], kw1['iters'] = 20, 10
    out = dict(fs=FS, c=c, res={})
    for name, S0 in starts.items():
        r = dict(runs=[], loss=[])
        fw, P, ur = run_true(S0, f, 40)
        r['start'] = (score(fw, P), ur, P)
        log(f'netrandom {name}: start as it is, open loop: '
            f'{np.round(score(fw, P)[0], 2)} dB, drive rms {np.round(ur, 2)}')
        log(f'netrandom {name}: solving through the network')
        S, fS, h = network_asd_drive(net, FS, afn, S0, f, u_rms_limit=u_rms,
                                     verbose=True, **kw0)
        r['loss'].append(h)
        goal = afn
        for run in range(NET_RAND_RUNS + 1):
            fw, P, ur = run_true(S, fS, 41 + run)
            sc = score(fw, P)
            r['runs'].append((sc, ur, P))
            log(f'netrandom {name}: network run {run}: '
                f'{np.round(sc[0], 2)} dB, {sc[1]:.0%} of lines within '
                f'3 dB, drive rms {np.round(ur, 2)}')
            if run == NET_RAND_RUNS:
                break
            # correct by what the network got wrong: measured / predicted
            Pn, fn = network_asd(net, FS, S, fS)
            miss = np.stack([np.interp(fw, fn, Pn[:, i]) / P[:, i]
                             for i in range(4)], 1)

            def goal(ff, g0=goal, fw=fw, miss=miss):
                m = np.stack([np.interp(ff, fw, miss[:, i])
                              for i in range(4)], 1)
                return g0(ff) * m ** 0.7

            S, fS, h = network_asd_drive(net, FS, goal, S, fS,
                                         u_rms_limit=u_rms, **kw1)
            r['loss'].append(h)
        r['fw'] = fw
        out['res'][name] = r
    save('netrandom', out)


# ---------------------------------------------------------------------------
# tables and plots
# ---------------------------------------------------------------------------
NAMES = dict(frf='FRF + TWR', fixed='fixed network',
             learn='learning network')
COLORS = dict(frf='tab:orange', fixed='tab:blue', learn='tab:red')


def main_window_err(tgt, y, tw):
    m = tw >= 1
    return np.sqrt(((y[m] - tgt[m]) ** 2).mean(0)) / tgt[m].std(0)


def tables(ramp, best, nr=None):
    lines = []
    w = lines.append
    if ramp is not None:
        R = ramp['res']
        w('LEVEL RAMP: -12 dB to 0 dB in 3 dB steps, 2 drives, controls at '
          'the 2 drive points,')
        w('4 accelerations measured, hardening joint. Identification at '
          '-12 dB only.')
        w('nrmse = rms error / rms target, mean over the 2 controls.')
        w('run 0 is the first drive at a level (before any correction at '
          'that level).')
        w('')
        hdr = '  level   ' + ''.join(f'{NAMES[k]:>26s}' for k in R)
        w('Response nrmse, run 0 -> after '
          f'{ramp["corrections"]} corrections')
        w(hdr)
        for i, L in enumerate(ramp['levels']):
            row = f'  {L:+3d} dB  '
            for k in R:
                e = R[k]['err'][i].mean(1)
                row += f'{e[0]:>12.1%} -> {e[-1]:>8.1%}  '
            w(row)
        w('')
        w('ASD error (rms dB over the band), run 0 -> final')
        w(hdr)
        for i, L in enumerate(ramp['levels']):
            row = f'  {L:+3d} dB  '
            for k in R:
                e = R[k]['asd'][i].mean(1)
                row += f'{e[0]:>10.2f} dB -> {e[-1]:>5.2f} dB '
            w(row)
        w('')
        w('Largest peak response / target peak on run 0 (over 1 = overtest)')
        w(hdr)
        for i, L in enumerate(ramp['levels']):
            row = f'  {L:+3d} dB  '
            for k in R:
                row += f'{R[k]["peak"][i].max():>26.2f}'
            w(row)
        w('')
        w("Network's own error on each level's first run (its free run on "
          'the drive, against the measurement)')
        w('  a warning: it grows by a steady factor per 3 dB, so the size of '
          'the next step can be judged from the trend before it is taken')
        w('  level        fixed network    learning network')
        for i, L in enumerate(ramp['levels']):
            mf = R['fixed']['model_err'][i][0]
            ml = R['learn']['model_err'][i][0]
            w(f'  {L:+3d} dB  {mf:>18.1%} {ml:>19.1%}')
        w('')
    if best is not None:
        rd = best['random']
        f, asd = rd['f'], rd['asd']
        inb = asd[:, 0] > 0
        w('=' * 78)
        w('BEST FIT, RANDOM: flat ASD 2-16 Hz on 4 uncorrelated controls, '
          '2 drives, 0 dB')
        w('rms dB error of each control ASD over the band, and the share '
          'of lines within +/-3 dB')
        w('                                        c1     c2     c3     c4'
          '   within 3 dB')
        lbl = dict(cpsd='pinv of full CPSD', asd='ASD fit, free cross terms',
                   asd_w='ASD fit, controls 1,3 weighted 3:1')
        for k in ('cpsd', 'asd', 'asd_w'):
            pr = rd['pred'][k]
            db = 10 * np.log10(pr[inb] / asd[inb])
            e = np.sqrt((db ** 2).mean(0))
            ok = (np.abs(db) <= 3).mean()
            w(f'  {lbl[k]:<36s}' + ''.join(f'{v:7.2f}' for v in e)
              + f'   {ok:6.0%}   linear prediction (the shortfall known '
              'before the test)')
            fw = rd['meas'][k]
            m = (fw >= ASD_BAND[0] + 0.5) & (fw <= ASD_BAND[1] - 0.5)
            ti = np.interp(fw[m], f, asd[:, 0])
            for it, P in enumerate(rd['iters'][k]):
                dbm = 10 * np.log10(P[m] / ti[:, None])
                e = np.sqrt((dbm ** 2).mean(0))
                ok = (np.abs(dbm) <= 3).mean()
                tag = ('open loop' if it == 0
                       else f'after {it} ASD correction(s)')
                w(f'  {"":<36s}' + ''.join(f'{v:7.2f}' for v in e)
                  + f'   {ok:6.0%}   nonlinear system, {tag}')
        w('')
        tr = best['transient']
        tgt, tw = tr['target'], tr['tw']
        w('=' * 78)
        w('BEST FIT, TRANSIENT: a field burst with a third force where the '
          'lab has no shaker; 2 lab drives, 4 controls')
        w(f'channel weights {[float(v) for v in tr["chw"]]}, main pulse '
          f'{TR_MAIN[0]}-{TR_MAIN[1]} s weight 1, the rest {TR_TIME_W}')
        w('nrmse over the main pulse, per control; true nonlinear system '
          'unless noted')
        w('                                        c1     c2     c3     c4')
        for k, lab in (('reach_eq', 'linear reachable part, equal wts'),
                       ('reach_w', 'linear reachable part, weighted')):
            e = main_window_err(tgt, tr[k], tw)
            w(f'  {lab:<36s}' + ''.join(f'{v:7.1%}' for v in e)
              + '   (prediction)')
        lbl = dict(frf='FRF pinv, equal weights',
                   frf_w='FRF pinv, channel weights',
                   lin_tw='linear model, channel+time wts',
                   net_tw='network, channel+time wts',
                   net_corr='network, after 1 correction')
        for k in lbl:
            e = main_window_err(tgt, tr['resp'][k], tw)
            w(f'  {lbl[k]:<36s}' + ''.join(f'{v:7.1%}' for v in e)
              + f'   drive rms {np.round(tr["drives"][k].std(0), 2)}')
    if nr is not None:
        w('')
        w('=' * 78)
        w('RANDOM THROUGH THE NETWORK: 2 drives, 4 flat ASDs (2-16 Hz), cross '
          'terms free, 0 dB')
        w('rms dB error of each control ASD on the nonlinear system, and the '
          'share of lines within +/-3 dB')
        w('                                        c1     c2     c3     c4'
          '   within 3 dB')
        lbl = dict(uncorrelated='uncorrelated drives (algorithm sets)',
                   buzz='buzz cross terms (Rattlesnake)',
                   asd_fit='linear optimal ASD fit')
        for k, r in nr['res'].items():
            (e, ok), _, _ = r['start']
            w(f'  {lbl[k]:<36s}' + ''.join(f'{v:7.2f}' for v in e)
              + f'   {ok:6.0%}   the start as it is (linear, open loop)')
            for i, ((e, ok), _, _) in enumerate(r['runs']):
                tag = ('network solve' if i == 0
                       else f'network, after {i} correction(s)')
                w(f'  {"":<36s}' + ''.join(f'{v:7.2f}' for v in e)
                  + f'   {ok:6.0%}   {tag}')
            h = r['loss'][0]
            w(f'  {"":<36s}network loss (rms dB, its own prediction): '
              f'first 10 iters {10 * np.sqrt(h[:10].mean()):.2f}, '
              f'last 10 {10 * np.sqrt(h[-10:].mean()):.2f}')
    return '\n'.join(lines) + '\n'


def plot_netrandom(d, path):
    import matplotlib.pyplot as plt
    res = d['res']
    col = dict(uncorrelated='tab:green', buzz='tab:orange',
               asd_fit='tab:blue')
    lbl = dict(uncorrelated='uncorrelated start', buzz='buzz start',
               asd_fit='linear ASD-fit start')
    fig = plt.figure(figsize=(12, 7.5))
    gs = fig.add_gridspec(2, 3)
    ax = fig.add_subplot(gs[:, 0])
    for k, r in res.items():
        h = np.concatenate(r['loss'])
        n0 = len(r['loss'][0])
        ax.semilogy(10 * np.sqrt(np.convolve(h, np.ones(5) / 5, 'valid')),
                    color=col[k], label=lbl[k])
        ax.axvline(n0, color='0.8', lw=0.8)
    ax.set_xlabel('iteration (after the line: closed-loop re-solves)')
    ax.set_ylabel('rms ASD error the network predicts, dB')
    ax.grid(True, which='both', alpha=0.3)
    ax.legend(fontsize=8)
    ax.set_title('Convergence', fontsize=10)
    for i in range(4):
        ax = fig.add_subplot(gs[i // 2, 1 + i % 2])
        ax.axhline(d['c'], color='k', lw=2, label='target')
        for k, r in res.items():
            ax.semilogy(r['fw'], r['runs'][-1][2][:, i], color=col[k],
                        lw=1, label=lbl[k])
        ax.set_xlim(0, 20)
        ax.set_ylim(d['c'] / 30, d['c'] * 30)
        ax.set_yscale('log')
        ax.set_title(f'control {i + 1}, last closed-loop run', fontsize=9)
        ax.grid(True, which='both', alpha=0.3)
        if i == 0:
            ax.legend(fontsize=7)
    fig.suptitle('Random through the FRF + network model, ASDs only, '
                 'cross terms free', fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_ramp(d, path_err, path_spread, path_time):
    import matplotlib.pyplot as plt
    R, levels = d['res'], d['levels']
    nrun = d['corrections'] + 1
    fig, ax = plt.subplots(figsize=(11, 4.6))
    for k in R:
        e = np.concatenate([x.mean(1) for x in R[k]['err']])
        x = np.arange(len(e))
        ax.semilogy(x, e, 'o-', color=COLORS[k], label=NAMES[k], ms=4)
        ax.semilogy(x[::nrun], e[::nrun], 'o', color=COLORS[k], ms=8,
                    mfc='none')
    for i, L in enumerate(levels):
        ax.axvline(i * nrun - 0.5, color='0.7', lw=0.8)
        ax.text(i * nrun + (nrun - 1) / 2, 1.02, f'{L:+d} dB', ha='center',
                transform=ax.get_xaxis_transform(), fontsize=9)
    ax.set_xlabel('run (circled: the first run at each level)')
    ax.set_ylabel('response nrmse, mean of the 2 controls')
    ax.grid(True, which='both', alpha=0.3)
    ax.legend(fontsize=9)
    ax.set_title('Level ramp: identification at -12 dB only', pad=18)
    fig.tight_layout()
    fig.savefig(path_err, dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 4.6))
    for k in ('fixed', 'learn'):
        m = [v[0] for v in R[k]['model_err']]
        e = [v[0].mean() for v in R[k]['err']]
        ax.semilogy(levels, m, 's--', color=COLORS[k],
                    label=f'{NAMES[k]}: model error')
        ax.semilogy(levels, e, 'o-', color=COLORS[k],
                    label=f'{NAMES[k]}: control error')
    e = [v[0].mean() for v in R['frf']['err']]
    ax.semilogy(levels, e, 'o-', color=COLORS['frf'],
                label=f'{NAMES["frf"]}: control error')
    ax.set_xticks(levels)
    ax.set_xlabel('level, dB')
    ax.set_ylabel('nrmse on the first run at the level')
    ax.grid(True, which='both', alpha=0.3)
    ax.legend(fontsize=8)
    ax.set_title("The network's own error as a warning", fontsize=10)
    fig.tight_layout()
    fig.savefig(path_spread, dpi=130)
    plt.close(fig)

    tgt = d['ref'] * 10 ** (levels[-1] / 20)
    t = np.arange(len(tgt)) / d['fs']
    sl = slice(int(10 * d['fs']), int(14 * d['fs']))
    fig, axs = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
    for ax, ch in zip(axs, d['controls']):
        ax.plot(t[sl], tgt[sl, ch], 'k', lw=1.6, label='target')
        for k in R:
            ax.plot(t[sl], R[k]['first'][sl, ch], color=COLORS[k], lw=0.9,
                    label=f'{NAMES[k]}, first run')
        ax.set_ylabel(f'accel. control {ch + 1}')
        ax.grid(True, alpha=0.3)
    axs[0].legend(fontsize=8, ncol=4, loc='upper right')
    axs[-1].set_xlabel('time, s')
    fig.suptitle('First run at 0 dB, before any correction at that level',
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(path_time, dpi=130)
    plt.close(fig)


def plot_bestfit(d, path_asd, path_time):
    import matplotlib.pyplot as plt
    rd = d['random']
    f, asd = rd['f'], rd['asd']
    fig, axs = plt.subplots(2, 2, figsize=(11, 7), sharex=True, sharey=True)
    lbl = dict(cpsd='pinv of full CPSD (open loop)',
               asd='ASD fit, closed loop',
               asd_w='ASD fit, c1 & c3 weighted, closed loop')
    col = dict(cpsd='tab:orange', asd='tab:blue', asd_w='tab:red')
    for i, ax in enumerate(axs.flat):
        ax.semilogy(f, np.where(asd[:, i] > 0, asd[:, i], np.nan), 'k',
                    lw=2, label='target')
        for k in ('cpsd', 'asd', 'asd_w'):
            P = rd['iters'][k][-1]
            ax.semilogy(rd['meas'][k], P[:, i], color=col[k], lw=1,
                        label=lbl[k])
        ax.set_xlim(0, 20)
        ax.set_title(f'control {i + 1}' + (' (priority)' if
                                           ASD_WEIGHTS[i] > 1 else ''),
                     fontsize=10)
        ax.grid(True, which='both', alpha=0.3)
    axs[0, 0].set_ylim(asd.max() * 1e-2, asd.max() * 30)
    axs[0, 0].legend(fontsize=7.5)
    for ax in axs[-1]:
        ax.set_xlabel('Hz')
    for ax in axs[:, 0]:
        ax.set_ylabel('ASD')
    fig.suptitle('Random, 2 drives for 4 uncorrelated flat ASDs, 0 dB on '
                 'the nonlinear system', fontsize=11)
    fig.tight_layout()
    fig.savefig(path_asd, dpi=130)
    plt.close(fig)

    tr = d['transient']
    t, tgt = tr['t'], tr['target']
    fig, axs = plt.subplots(4, 1, figsize=(11, 9), sharex=True)
    show = dict(frf=('FRF pinv, equal weights', 'tab:orange'),
                net_corr=('network, weighted, 1 correction', 'tab:red'))
    for i, ax in enumerate(axs):
        ax.axvspan(*TR_MAIN, color='0.93')
        ax.plot(t, tgt[:, i], 'k', lw=1.8, label='target')
        ax.plot(t, tr['reach_w'][:, i], color='0.5', ls=':', lw=1.2,
                label='reachable part (linear, weighted)')
        for k, (lab, c) in show.items():
            ax.plot(t, tr['resp'][k][:, i], color=c, lw=1, label=lab)
        ax.set_ylabel(f'c{i + 1}' + (' (w 1)' if tr['chw'][i] >= 1
                                     else f' (w {tr["chw"][i]})'))
        ax.grid(True, alpha=0.3)
        ax.set_xlim(TR_MAIN[0] - 0.2, TR_MAIN[1] + 0.8)
    axs[0].legend(fontsize=8, ncol=4, loc='upper right')
    axs[-1].set_xlabel('time, s (shaded: main pulse, weight 1)')
    fig.suptitle('Transient: field burst made with 3 forces, '
                 'replicated with 2 drives',
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(path_time, dpi=130)
    plt.close(fig)


def plots():
    import matplotlib
    matplotlib.use('Agg')
    ramp, best, nr = load('ramp'), load('bestfit'), load('netrandom')
    if ramp is None and best is None and nr is None:
        log('nothing to plot yet')
        return
    text = tables(ramp, best, nr)
    (OUT / 'tables.txt').write_text(text, encoding='utf-8')
    print(text)
    if ramp is not None:
        plot_ramp(ramp, OUT / 'ramp_error.png', OUT / 'ramp_model_error.png',
                  OUT / 'ramp_time.png')
    if best is not None:
        plot_bestfit(best, OUT / 'bestfit_asd.png', OUT / 'bestfit_time.png')
    if nr is not None:
        plot_netrandom(nr, OUT / 'netrandom.png')
    log(f'written to {OUT}/')


CASES = dict(ramp=case_ramp, bestfit=case_bestfit, netrandom=case_netrandom)


def main(args=None):
    global QUICK, OUT
    args = list(sys.argv[1:] if args is None else args)
    if '--quick' in args:
        QUICK = True
        OUT = OUT.parent / 'level_ramp_quick'
        args.remove('--quick')
    todo = args or list(CASES) + ['plot']
    for a in todo:
        if a == 'plot':
            continue
        if a not in CASES:
            raise SystemExit(f'unknown case {a!r}; choose from '
                             f'{", ".join(CASES)} or plot')
        log(f'{a}: started')
        CASES[a]()
        log(f'{a}: done')
    plots()


if __name__ == '__main__':
    main()
