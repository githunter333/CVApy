"""
cva_spectra_file.py
===================
Read stored spectra from a file and run the spectra-only analysis
(cva_spectra.analyze_spectra) on them. This is the part of the GUI's
"Analyse Spectra File" that does not need a window.

    arrays, texts = load_arrays('mytest.mat')      # numeric and text arrays
    roles = guess_roles(arrays, texts)             # which array is what
    res = analyze_file(arrays, roles, texts, n_avg=72, label='mytest')
    res.table()

Files: MATLAB .mat (up to v7.2 through scipy; v7.3 through h5py) and NumPy
.npz.

Roles (see analyze_spectra for what each must hold):

    freq       frequency vector, Hz
    s_resp     response spectral density, (F, n_out)
    c_resp     response cross-spectral matrix; its diagonal is used
    coherence  (multiple) coherence, (F, n_out)
    H          frequency responses, (n_out, n_in, F)
    c_in       input cross-spectral matrix, (n_in, n_in, F)
    c_in_resp  input-to-response cross-spectra, (n_in, n_out, F)
    s_in       input spectral density, (F, n_in)
    names      response channel names

The response needs s_resp or c_resp, and the coherence needs one of:
coherence; H with c_in; c_in_resp with c_in.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

ROLES = ('freq', 's_resp', 'c_resp', 'coherence', 'H', 'c_in', 'c_in_resp',
         's_in', 'names')
ROLE_LABELS = {
    'freq':      'Frequencies (Hz)',
    's_resp':    'Response spectral density',
    'c_resp':    'Response cross-spectral matrix',
    'coherence': 'Coherence with the inputs',
    'H':         'Frequency responses (FRF)',
    'c_in':      'Input cross-spectral matrix',
    'c_in_resp': 'Input-to-response cross-spectra',
    's_in':      'Input spectral density',
    'names':     'Response channel names',
}


# ---------------------------------------------------------------------------
# reading
# ---------------------------------------------------------------------------
def _texts_from(v) -> Optional[List[List[str]]]:
    """Columns of text from a MATLAB cell array or a string array: a list
    of columns, each a list of strings, or None if there is no text."""
    a = np.asarray(v)
    if a.dtype.kind in 'US':
        col = [str(x).strip() for x in a.ravel()]
        return [col] if col else None
    if a.dtype != object or a.size == 0:
        return None
    a = a.reshape(a.shape[0], -1) if a.ndim >= 2 else a.reshape(-1, 1)
    cols = []
    for c in range(a.shape[1]):
        col = []
        for x in a[:, c]:
            x = np.asarray(x)
            if x.dtype.kind in 'US' and x.size:
                col.append(str(x.ravel()[0]).strip())
            else:
                col = None
                break
        if col:
            cols.append(col)
    return cols or None


def load_arrays(path) -> Tuple[Dict[str, np.ndarray], Dict[str, list]]:
    """Numeric arrays and text arrays in a .mat or .npz file.

    Returns (arrays, texts): arrays maps each variable name to a numeric
    array; texts maps a name to its columns of strings (channel names)."""
    p = Path(path)
    arrays, texts = {}, {}
    if p.suffix.lower() == '.npz':
        with np.load(p, allow_pickle=False) as z:
            for k in z.files:
                a = z[k]
                if a.dtype.kind in 'US':
                    texts[k] = [[str(x) for x in a.ravel()]]
                elif a.dtype.kind in 'fciub':
                    arrays[k] = a
        return arrays, texts
    try:
        import scipy.io as sio
        m = sio.loadmat(p)
        for k, v in m.items():
            if k.startswith('__'):
                continue
            a = np.asarray(v)
            if a.dtype.kind in 'fciub' and a.size > 0:
                arrays[k] = a
            else:
                t = _texts_from(a)
                if t:
                    texts[k] = t
    except NotImplementedError:                 # MATLAB v7.3 is HDF5
        import h5py
        with h5py.File(p, 'r') as f:
            for k, d in f.items():
                if not isinstance(d, h5py.Dataset):
                    continue
                a = d[()]
                if getattr(a, 'dtype', None) is None:
                    continue
                if a.dtype.names and {'real', 'imag'} <= set(a.dtype.names):
                    a = a['real'] + 1j * a['imag']
                if a.dtype.kind in 'fciub' and a.size > 0:
                    arrays[k] = np.asarray(a).T   # MATLAB order
    return arrays, texts


def describe(a) -> str:
    """Shape and kind of an array, for a list of variables."""
    a = np.asarray(a)
    kind = 'complex' if a.dtype.kind == 'c' else 'real'
    return f"{' x '.join(str(n) for n in a.shape)}  {kind}"


# ---------------------------------------------------------------------------
# guessing which array is what
# ---------------------------------------------------------------------------
def _is_freq(a) -> bool:
    a = np.asarray(a)
    if a.dtype.kind == 'c' or a.size < 8 or max(a.shape) != a.size:
        return False
    d = np.diff(a.ravel().astype(float))
    return bool(np.all(d > 0) and np.ptp(d) <= 1e-6 * abs(a.ravel()[-1]))


def _has_freq_axis(a, F) -> bool:
    return F in np.asarray(a).shape


def candidates(arrays: Dict[str, np.ndarray], role: str,
               F: Optional[int] = None, texts: Optional[dict] = None
               ) -> List[str]:
    """Names of the variables that could fill a role, by shape alone."""
    if role == 'names':
        return sorted(texts or {})
    out = []
    for k, a in arrays.items():
        a = np.asarray(a)
        sq = np.squeeze(a)
        if role == 'freq':
            ok = _is_freq(a)
        elif F is None:
            ok = False
        elif role in ('s_resp', 's_in', 'coherence'):
            ok = (a.dtype.kind != 'c' and sq.ndim in (1, 2)
                  and _has_freq_axis(sq, F) and not _is_freq(a))
        elif role in ('c_resp', 'c_in'):
            rest = [n for n in a.shape if n != F]
            ok = a.ndim == 3 and _has_freq_axis(a, F) and (
                len(rest) == 2 and rest[0] == rest[1] or
                len(rest) < 2)
        else:                                   # H, c_in_resp
            ok = a.ndim == 3 and _has_freq_axis(a, F)
        if ok:
            out.append(k)
    return out


def _pick(names: List[str], want: Tuple[str, ...], avoid: Tuple[str, ...] = (),
          ) -> Optional[str]:
    """First name containing one of `want` and none of `avoid`; names are
    compared in lower case, shortest first so 'Hfull' beats 'Hfull_old'."""
    for k in sorted(names, key=lambda s: (len(s), s)):
        low = k.lower()
        if any(w in low for w in want) and not any(x in low for x in avoid):
            return k
    return None


def _dims(a, F):
    """The two non-frequency sizes of a 3-D array, in order."""
    return [n for i, n in enumerate(np.asarray(a).shape)
            if n != F or np.asarray(a).shape.count(F) > 1 and i < 2][:2]


def guess_roles(arrays: Dict[str, np.ndarray],
                texts: Optional[dict] = None) -> Dict[str, Optional[str]]:
    """A first assignment of variables to roles, from names and shapes. It
    is a starting point for the user to correct, not a decision.

    Arrays whose name marks them as something else are avoided: check
    copies ('chk'), and eigenvalue or singular-value spectra, which have
    the shape of spectral densities but are not ('S_...' beside a 'C...'
    matrix of the same channels)."""
    roles: Dict[str, Optional[str]] = {r: None for r in ROLES}
    fc = candidates(arrays, 'freq')
    roles['freq'] = (_pick(fc, ('freq',)) or
                     next((k for k in fc if k.lower() in ('f', 'fr', 'hz')),
                          None) or (fc[0] if fc else None))
    if roles['freq'] is None:
        return roles
    F = np.asarray(arrays[roles['freq']]).size
    avoid = ('chk', 'check', 'old', 'min', 'cor')

    # frequency responses: non-square three-dimensional, named H or frf
    three = candidates(arrays, 'H', F)
    nonsq = [k for k in three if len(set(_dims(arrays[k], F))) == 2]
    roles['H'] = (_pick(nonsq, ('frf', 'h'), avoid) or
                  (nonsq[0] if nonsq else None))
    n_out = n_in = None
    if roles['H']:
        n_out, n_in = _dims(arrays[roles['H']], F)

    square = [k for k in candidates(arrays, 'c_resp', F)
              if len(set(_dims(arrays[k], F))) == 1]

    def size(k):
        return _dims(arrays[k], F)[0]
    ins = [k for k in square if n_in is None or size(k) == n_in]
    outs = [k for k in square if n_out is None or size(k) == n_out]
    roles['c_in'] = _pick(ins, ('inp', 'in', 'uu', 'xx', 'drive', 'exc'),
                          avoid + ('rsp', 'resp'))
    roles['c_resp'] = _pick(
        [k for k in outs if k != roles['c_in']],
        ('rsp', 'resp', 'out', 'yy'), avoid + ('inp',))
    if roles['c_resp'] and n_out is None:
        n_out = size(roles['c_resp'])

    two = candidates(arrays, 'coherence', F)

    def cols(k):
        a = np.squeeze(np.asarray(arrays[k]))
        return 1 if a.ndim == 1 else [n for n in a.shape if n != F][0] \
            if any(n != F for n in a.shape) else F
    fit_out = [k for k in two if n_out is None or cols(k) == n_out]
    roles['coherence'] = _pick(
        [k for k in fit_out
         if 0.0 <= np.nanmin(arrays[k]) and np.nanmax(arrays[k]) <= 1.0001],
        ('coh', 'gam'), avoid)
    # prefer the same channel set as the frequency responses, e.g.
    # 'Mcoh_target' beside 'Htarget'
    if roles['H'] and roles['coherence']:
        tag = roles['H'].lower().lstrip('h_')
        same = [k for k in fit_out if tag and tag in k.lower()
                and 'coh' in k.lower()]
        if same:
            roles['coherence'] = same[0]
    if roles['H'] and roles['c_resp']:
        tag = roles['H'].lower().lstrip('h_')
        same = [k for k in outs if tag and tag in k.lower()
                and not any(x in k.lower() for x in avoid)]
        if same:
            roles['c_resp'] = sorted(same, key=len)[0]
    if roles['c_resp'] is None:
        roles['s_resp'] = _pick(fit_out, ('psd', 'asd', 'gyy', 'syy', 'rsp',
                                          'resp', 'out'),
                                avoid + ('coh', 'inp'))
    if roles['c_in'] is None:
        fit_in = [k for k in two if n_in is None or cols(k) == n_in]
        roles['s_in'] = _pick(fit_in, ('inp', 'gxx', 'sxx', 'suu', 'drive',
                                       'exc'), avoid + ('coh', 'rsp'))
    if n_out is None:
        k = roles['s_resp'] or roles['coherence']
        n_out = cols(k) if k else None
    if n_out and texts:
        fit = [k for k, cols_ in texts.items()
               if any(len(c) == n_out for c in cols_)]
        tag = (roles['c_resp'] or roles['H'] or '').lower().lstrip('ch_')
        roles['names'] = (next((k for k in fit if tag and tag in k.lower()),
                               None) or (fit[0] if fit else None))
    return roles


def channel_names(texts: Optional[dict], key: Optional[str], n_out: int
                  ) -> Optional[List[str]]:
    """The column of a text variable that has one entry per response and
    looks most like names (not all alike, not all numbers)."""
    if not texts or not key or key not in texts:
        return None
    best = None
    for col in texts[key]:
        if len(col) != n_out:
            continue
        score = len(set(col)) + sum(any(ch.isalpha() for ch in s)
                                    for s in col)
        if best is None or score > best[0]:
            best = (score, col)
    return list(best[1]) if best else None


# ---------------------------------------------------------------------------
# running
# ---------------------------------------------------------------------------
def check_roles(roles: Dict[str, Optional[str]]) -> Optional[str]:
    """None if the roles are enough to run, else what is missing."""
    has = {r for r, k in roles.items() if k}
    if 'freq' not in has:
        return 'Choose the frequency vector.'
    if not has & {'s_resp', 'c_resp'}:
        return ('Choose the response spectral density, or the response '
                'cross-spectral matrix.')
    if not ('coherence' in has or {'H', 'c_in'} <= has
            or {'c_in_resp', 'c_in'} <= has):
        return ('Choose the coherence, or the frequency responses with the '
                'input cross-spectral matrix, or the input-to-response '
                'cross-spectra with the input cross-spectral matrix. '
                'Frequency responses alone give only the coherent part.')
    if not has & {'s_in', 'c_in'}:
        return ('Choose the input spectral density or the input '
                'cross-spectral matrix; the excitation band is found from '
                'it.')
    return None


def analyze_file(arrays: Dict[str, np.ndarray],
                 roles: Dict[str, Optional[str]],
                 texts: Optional[dict] = None, n_avg: int = 0,
                 label: str = ''):
    """Run analyze_spectra with the chosen variables.

    Where the cross-spectra are there (H or c_in_resp, with c_in) they are
    used, because only they allow the check at half the frequency
    resolution that marks a share as "at most". If a coherence was chosen
    as well, the two are compared: when they disagree (median difference
    above 0.05, or the cross-spectra fail the consistency check), the
    chosen coherence is used and res.route_note says so."""
    from cva_spectra import analyze_spectra
    problem = check_roles(roles)
    if problem:
        raise ValueError(problem)

    def get(role):
        k = roles.get(role)
        return None if not k else np.asarray(arrays[k])
    freq = get('freq').astype(float).ravel()
    kw = dict(s_resp=get('s_resp') if not roles.get('c_resp') else None,
              c_resp=get('c_resp'), s_in=get('s_in'), c_in=get('c_in'))
    for k in ('s_resp', 's_in'):
        if kw.get(k) is not None:
            kw[k] = np.squeeze(np.asarray(kw[k], float))
    coh = get('coherence')
    if coh is not None:
        coh = np.squeeze(np.asarray(coh, float))
    cross = None
    if roles.get('c_in') and roles.get('H'):
        cross = dict(H=get('H'))
    elif roles.get('c_in') and roles.get('c_in_resp'):
        cross = dict(c_in_resp=get('c_in_resp'))
    res, note = None, ''
    if cross is not None:
        try:
            res = analyze_spectra(freq, label=label, n_avg=n_avg, **kw,
                                  **cross)
            note = ('coherence formed from the '
                    + ('frequency responses' if 'H' in cross
                       else 'input-to-response cross-spectra')
                    + ' and the input cross-spectral matrix')
            if coh is not None:
                c = coh if coh.shape == res.coh.shape else coh.T
                if c.shape == res.coh.shape:
                    diff = float(np.median(np.abs(
                        np.clip(c, 0, 1) - res.coh)))
                    if diff > 0.05:
                        res = None
                        note = (f'the chosen coherence differs from the one '
                                f'formed from the cross-spectra (median '
                                f'difference {diff:.2f}); the chosen '
                                f'coherence is used')
                    else:
                        note += (f'; it agrees with the chosen coherence '
                                 f'(median difference {diff:.3f})')
        except ValueError as exc:
            if coh is None:
                raise
            res, note = None, (f'the cross-spectra could not be used '
                               f'({exc}); the chosen coherence is used')
    if res is None:
        res = analyze_spectra(freq, label=label, n_avg=n_avg,
                              coherence=coh, **kw)
        note = note or 'the chosen coherence is used as it stands'
    res.route_note = note
    names = channel_names(texts, roles.get('names'), res.s_tot.shape[1])
    if names:
        res.names = names
    return res
