"""
cva_uff.py
==========
Time histories from Universal File Format (UFF / UNV) files.

Only dataset 58 (function at a node) is read, in its text form and its
binary form (58b). Of those, only time histories are kept: real values,
function type 0 (general) or 1 (time response), or an abscissa in seconds.
Spectra and frequency responses in the same file are skipped and counted.

    from cva_uff import uff_record
    rec = uff_record('Test1t.unv')
    rec['data']      # samples by channels
    rec['names']     # '1X+', '2Y+', ... (node and direction)
    rec['fs']        # from the abscissa spacing

When the time histories differ in length or rate, the largest group with
one length and one rate is the record; the rest are counted in rec['note'].

A channel is marked as an excitation when the file says it is a force
(specific data type 13) or its units are a force (lbf, N, ...).
"""
from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

import numpy as np

UFF_SUFFIXES = ('.uff', '.unv', '.uf')

_DIRS = {1: 'X+', 2: 'Y+', 3: 'Z+', 4: 'RX+', 5: 'RY+', 6: 'RZ+',
         -1: 'X-', -2: 'Y-', -3: 'Z-', -4: 'RX-', -5: 'RY-', -6: 'RZ-'}
_FORCE_UNITS = {'lbf', 'lb', 'lbs', 'n', 'kn', 'newton', 'newtons', 'force'}
_FLOAT = re.compile(rb'[-+]?(?:\d+\.?\d*|\.\d+)(?:[EeDd][-+]?\d+)?')


def looks_like_uff(path) -> bool:
    """True for a .uff/.unv name, or a file whose first line is '-1'
    followed by a dataset number (UFF written with no extension)."""
    p = Path(path)
    if p.suffix.lower() in UFF_SUFFIXES:
        return True
    try:
        with open(p, 'rb') as fh:
            head = fh.read(200).split(b'\n')
    except OSError:
        return False
    lines = [ln.rstrip(b'\r') for ln in head[:3]]
    # '    -1' (I6) then the dataset number (I6, or '58b' and its fields);
    # a column of numbers that happens to start at -1 does not look so
    return (len(lines) >= 2 and lines[0] == b'    -1'
            and re.fullmatch(rb' *\d{2,6}b?(\s.*)?', lines[1]) is not None)


# =============================================================================
# reading the datasets
# =============================================================================

class _Lines:
    """Line reader over the file's bytes that can also take a run of raw
    bytes (for the binary datasets)."""

    def __init__(self, buf: bytes):
        self.b, self.pos = buf, 0

    def line(self):
        if self.pos >= len(self.b):
            return None
        end = self.b.find(b'\n', self.pos)
        if end < 0:
            end = len(self.b)
        out = self.b[self.pos:end].rstrip(b'\r')
        self.pos = end + 1
        return out

    def take(self, n: int) -> bytes:
        out = self.b[self.pos:self.pos + n]
        self.pos += n
        return out

    def skip_to_end(self):
        """Past the '-1' that closes the dataset."""
        while True:
            ln = self.line()
            if ln is None or ln.strip() == b'-1':
                return


def _int(s, default=0):
    try:
        return int(s)
    except (TypeError, ValueError):
        return default


def _num(s: bytes) -> float:
    return float(s.replace(b'D', b'E').replace(b'd', b'e'))


def _record6(ln: str):
    """Function type, response node and direction, reference node and
    direction. Fixed columns per the format, split as a fallback."""
    try:
        return (int(ln[0:5]), int(ln[41:51]), int(ln[51:55]),
                int(ln[66:76]), int(ln[76:80]))
    except ValueError:
        t = ln.split()
        if len(t) >= 10:
            return (_int(t[0]), _int(t[5]), _int(t[6]), _int(t[8]),
                    _int(t[9]))
        return (_int(t[0]) if t else 0, 0, 0, 0, 0)


def _axis(ln: str):
    """(specific data type, label, units) from records 8 to 11."""
    kind = _int(ln[0:10].strip() or '0')
    return kind, ln[26:46].strip(), ln[47:].strip()


def _ascii_values(block: bytes, want: int) -> np.ndarray:
    if b'D' in block or b'd' in block:
        block = block.replace(b'D', b'E').replace(b'd', b'e')
    try:
        v = np.array(block.split(), float)
        if v.size == want:
            return v
    except ValueError:
        pass
    # fields that run into each other ("-1.2E+00-3.4E+00")
    return np.array([_num(m) for m in _FLOAT.findall(block)], float)


def _dataset58(r: _Lines, binary: dict = None):
    """One dataset 58, the reader placed just after its number line."""
    head = []
    for _ in range(11):
        ln = r.line()
        if ln is None:
            return None
        head.append(ln.decode('latin-1'))
    ftype, node, dirn, ref_node, ref_dir = _record6(head[5])
    t7 = head[6].replace('D', 'E').split()
    otype, n, even = _int(t7[0]), _int(t7[1]), _int(t7[2])
    x0, dx = float(t7[3]), float(t7[4])
    xkind, _, xunits = _axis(head[7])
    ykind, ylabel, yunits = _axis(head[8])
    _, _, dunits = _axis(head[9])
    complex_ = otype in (5, 6)
    per = (2 if complex_ else 1) * (1 if even else 2)

    if binary is not None:
        if binary['fp'] != 2:
            r.skip_to_end()
            raise ValueError('binary UFF in a floating-point format other '
                             'than IEEE is not read')
        raw = r.take(binary['nbytes'])
        r.skip_to_end()
        size = 8 if otype in (4, 6) else 4
        dt = ('<' if binary['order'] == 1 else '>') + f'f{size}'
        vals = np.frombuffer(raw[:len(raw) - len(raw) % size], dtype=dt)
        vals = vals.astype(float)
    else:
        start = end = r.pos
        while True:
            end = r.pos
            ln = r.line()
            if ln is None or ln.strip() == b'-1':
                break
        vals = _ascii_values(r.b[start:end], n * per)

    return dict(ftype=ftype, node=node, dir=dirn, ref_node=ref_node,
                ref_dir=ref_dir, otype=otype, n=n, even=even, x0=x0, dx=dx,
                xkind=xkind, xunits=xunits, ykind=ykind, ylabel=ylabel,
                yunits=yunits, dunits=dunits, complex=complex_, values=vals,
                ids=[h.strip() for h in head[:5]])


def read_datasets(path):
    """Every dataset 58 in the file, as dicts; other datasets are skipped.
    Returns (datasets, number of other datasets skipped)."""
    r = _Lines(Path(path).read_bytes())
    out, other = [], 0
    while True:
        ln = r.line()
        if ln is None:
            break
        if ln.strip() != b'-1':
            continue
        num = r.line()
        if num is None:
            break
        tok = num.split()
        if not tok:
            continue
        kind = tok[0].decode('latin-1').lower()
        binary = None
        if kind.endswith('b') and len(tok) >= 5:
            binary = dict(order=_int(tok[1], 1), fp=_int(tok[2], 2),
                          nlines=_int(tok[3], 11), nbytes=_int(tok[4]))
        if kind.rstrip('b') != '58':
            other += 1
            if binary is not None:                  # skip its header and
                for _ in range(binary['nlines']):   # its bytes
                    r.line()
                r.take(binary['nbytes'])
            r.skip_to_end()
            continue
        try:
            d = _dataset58(r, binary)
        except ValueError:
            other += 1
            continue
        if d is None:
            break
        out.append(d)
    return out, other


# =============================================================================
# the record: time histories of one length and one rate
# =============================================================================

def _is_time(d) -> bool:
    return (not d['complex'] and d['n'] > 1
            and (d['ftype'] in (0, 1) or d['xkind'] == 17
                 or 'sec' in d['xunits'].lower()))


def _even(d):
    """(x0, dx, values) with the abscissa evenly spaced, or None."""
    v = d['values']
    if d['even']:
        return d['x0'], d['dx'], v[:d['n']]
    x, y = v[0::2][:d['n']], v[1::2][:d['n']]
    if len(x) < 3:
        return None
    step = np.diff(x)
    if np.std(step) > 1e-3 * abs(np.mean(step)):
        return None
    return float(x[0]), float(np.mean(step)), y


def _name(d, k):
    if d['node']:
        return f"{d['node']}{_DIRS.get(d['dir'], '')}"
    for s in (d['ids'][3], d['ids'][0]):
        if s and s.upper() != 'NONE':
            return s[:24]
    return f'dataset {k + 1}'


def _units(d):
    u = d['yunits'] if d['yunits'].upper() != 'NONE' else ''
    den = d['dunits'] if d['dunits'].upper() != 'NONE' else ''
    return f'{u}/{den}' if u and den else u


def _is_force(d):
    return d['ykind'] == 13 or _units(d).strip().lower() in _FORCE_UNITS


@lru_cache(maxsize=8)
def _cached(path: str, mtime: float, size: int):
    sets, other = read_datasets(path)
    groups = {}
    skipped = other
    for k, d in enumerate(sets):
        if not _is_time(d):
            skipped += 1
            continue
        ev = _even(d)
        if ev is None or len(ev[2]) < d['n']:
            skipped += 1
            continue
        key = (d['n'], round(ev[1], 12))
        groups.setdefault(key, []).append((k, d, ev))
    if not groups:
        kinds = sorted({d['ftype'] for d in sets})
        raise ValueError(
            f'{Path(path).name} holds no time histories (dataset 58 with '
            f'real values over time). Function types found: {kinds}; '
            f'frequency responses and spectra are not read.')
    key = max(groups, key=lambda g: len(groups[g]))
    chans = groups[key]
    skipped += sum(len(g) for kk, g in groups.items() if kk != key)
    names = [_name(d, k) for k, d, _ in chans]
    seen = {}
    for i, nm in enumerate(names):          # same node and direction twice
        if names.count(nm) > 1:
            seen[nm] = seen.get(nm, 0) + 1
            names[i] = f'{nm} ({seen[nm]})'
    dx = chans[0][2][1]
    fs = 1.0 / dx
    # the step is printed to five or six digits (9.7656E-04 for 1024 Hz):
    # take the whole number of hertz it stands for
    if abs(fs - round(fs)) < 1e-4 * fs:
        fs = float(round(fs))
    data = np.column_stack([ev[2] for _, _, ev in chans])
    note = (f'{len(chans)} time histories of {key[0]} samples'
            + (f'; {skipped} other datasets not used' if skipped else ''))
    return dict(data=data, names=names,
                units=[_units(d) for _, d, _ in chans],
                inputs=[i for i, (_, d, _) in enumerate(chans)
                        if _is_force(d)],
                fs=fs, t0=chans[0][2][0], note=note)


def uff_record(path) -> dict:
    """The time histories in a UFF file, as one record:
    data (samples by channels), names, units, inputs (columns that are a
    force), fs, t0 and a note on what was left out."""
    p = Path(path)
    st = p.stat()
    rec = _cached(str(p.resolve()), st.st_mtime, st.st_size)
    return dict(rec, data=rec['data'].copy())
