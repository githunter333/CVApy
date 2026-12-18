#!/usr/bin/env python3
"""
npzinfo.py — what is in each .npz file.

    python npzinfo.py FILE_OR_FOLDER [...]          # folders are searched recursively
    python npzinfo.py results --stats               # add min / max / mean of each array
    python npzinfo.py ~/Code --csv npz_list.csv     # also write one row per array

For every array in every file it prints the name, shape, dtype and size.
Shape and dtype are read from each array's header, so even large files are
listed quickly without loading their data. Arrays of length one or short
strings have their value shown.

Object arrays (pickled Python objects) are listed but never loaded: loading
a pickle can run code, so only open those with allow_pickle=True from a
source you trust.
"""
import argparse
import csv
import sys
import zipfile
from pathlib import Path

import numpy as np


def human(n):
    for unit in ('B', 'kB', 'MB', 'GB'):
        if n < 1024 or unit == 'GB':
            return f'{n:.0f} {unit}' if unit == 'B' else f'{n:.1f} {unit}'
        n /= 1024


def headers(path):
    """(name, shape, dtype) of each array, read from the headers only."""
    out = []
    with zipfile.ZipFile(path) as z:
        for info in z.infolist():
            if not info.filename.endswith('.npy'):
                continue
            with z.open(info) as f:
                major, _ = np.lib.format.read_magic(f)
                read = (np.lib.format.read_array_header_1_0 if major == 1
                        else np.lib.format.read_array_header_2_0)
                shape, _, dtype = read(f)
            out.append((info.filename[:-4], shape, dtype))
    return out


def dtype_name(dtype):
    """dtype as text; a structured one by its field names."""
    if dtype.names:
        names = ', '.join(dtype.names)
        return 'struct(' + (names if len(names) <= 50 else names[:47] + '...') + ')'
    return str(dtype)


def preview(arr):
    """A short description of the values of a small or numeric array."""
    if arr.size == 1:
        v = arr.reshape(-1)[0]
        s = repr(v.item() if hasattr(v, 'item') else v)
        return s if len(s) <= 60 else s[:57] + '...'
    if arr.dtype.kind in 'US' and arr.size <= 8:
        return ', '.join(str(v) for v in arr.reshape(-1))[:60]
    return ''


def stats(arr):
    if arr.dtype.kind not in 'biufc' or arr.size == 0:
        return ''
    a = np.abs(arr) if arr.dtype.kind == 'c' else arr
    a = a.astype(float, copy=False)
    fin = np.isfinite(a)
    if not fin.any():
        return 'all NaN/inf'
    tag = '|x| ' if arr.dtype.kind == 'c' else ''
    s = (f'{tag}min {np.min(a[fin]):.4g}  max {np.max(a[fin]):.4g}  '
         f'mean {np.mean(a[fin]):.4g}')
    if not fin.all():
        s += f'  ({(~fin).sum()} NaN/inf)'
    return s


def describe(path, want_stats, rows):
    try:
        arrays = headers(path)
    except Exception as e:                     # not a valid npz
        print(f'\n{path}  -  cannot read: {type(e).__name__}: {e}')
        return
    print(f'\n{path}  ({human(path.stat().st_size)}, {len(arrays)} arrays)')
    if not arrays:
        return
    width = max(len(n) for n, _, _ in arrays)
    with np.load(path, allow_pickle=False) as data:
        for name, shape, dtype in arrays:
            obj = dtype.hasobject
            note = ''
            if obj:
                note = 'object array (pickled), not loaded'
            elif int(np.prod(shape)) <= 8 or want_stats:
                arr = data[name]
                note = preview(arr)
                if want_stats and not note:
                    note = stats(arr)
            shp = 'x'.join(str(s) for s in shape) if shape else 'scalar'
            dt = dtype_name(dtype)
            print(f'  {name:<{width}}  {shp:>16}  {dt:<10} {note}')
            rows.append(dict(file=str(path), array=name, shape=shp,
                             dtype=dt, note=note))


def main():
    ap = argparse.ArgumentParser(
        description='List the arrays in .npz files (folders are searched '
                    'recursively).')
    ap.add_argument('paths', nargs='+', type=Path)
    ap.add_argument('--stats', action='store_true',
                    help='load each numeric array and show min/max/mean')
    ap.add_argument('--csv', type=Path,
                    help='also write one row per array to this CSV file')
    a = ap.parse_args()
    # a Windows console or a redirected output may not take every character
    try:
        sys.stdout.reconfigure(errors='replace')
    except AttributeError:
        pass

    files = []
    for p in a.paths:
        p = p.expanduser()
        if p.is_dir():
            files += sorted(q for q in p.rglob('*.npz')
                            if '.git' not in q.parts)
        elif p.exists():
            files.append(p)
        else:
            print(f'not found: {p}', file=sys.stderr)
    if not files:
        print('no .npz files found')
        return
    rows = []
    for f in files:
        describe(f, a.stats, rows)
    print(f'\n{len(files)} files, {len(rows)} arrays')
    if a.csv:
        with open(a.csv, 'w', newline='') as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f'written: {a.csv}')


if __name__ == '__main__':
    main()
