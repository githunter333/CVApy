#!/usr/bin/env python3
"""
check_install.py
================
One command to tell whether CVApy is installed and working on this computer.
Run it from the CVApy folder with the cvapy environment active:

    python check_install.py

It checks the Python version and each package, starts the Qt library the GUI
uses (without opening a window), checks PyTorch in a separate process the way
the GUI uses it, and runs the nonlinearity report on the sample record
bltimedatashort.txt into results/check_install/. Each step prints OK or
FAILED with the reason; the last line says whether everything passed.
"""
import importlib
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
os.chdir(HERE)
sys.path.insert(0, str(HERE))
os.environ.setdefault('MPLBACKEND', 'Agg')       # no windows from this check

failures = []


def step(name, fn):
    t0 = time.time()
    print(f'{name:<44}', end='', flush=True)
    try:
        note = fn()
    except Exception as exc:                            # noqa: BLE001
        print('FAILED')
        print('    ' + ''.join(traceback.format_exception_only(exc)).strip()
              .replace('\n', '\n    '))
        failures.append(name)
        return
    extra = f'  ({note})' if note else ''
    print(f'OK  {time.time() - t0:5.1f} s{extra}')


def python_version():
    v = sys.version_info
    if v < (3, 11):
        raise RuntimeError(f'Python {v.major}.{v.minor} is too old; '
                           'CVApy is tested on 3.13')
    return f'{v.major}.{v.minor}.{v.micro} at {sys.executable}'


def package(mod):
    def check():
        m = importlib.import_module(mod)
        return getattr(m, '__version__', '')
    return check


def qt():
    from PySide6.QtWidgets import QApplication
    # The real platform plugin on Windows and the Mac, so that a broken Qt
    # install shows here; no window is opened. Headless Linux has no display.
    if sys.platform.startswith('linux') and not os.environ.get('DISPLAY'):
        os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
    QApplication.instance() or QApplication([])
    import PySide6
    return PySide6.__version__


def torch_in_child():
    # The GUI imports PyTorch only in a child process; do the same, so that a
    # broken PyTorch shows up here as a message, not as Python vanishing.
    r = subprocess.run(
        [sys.executable, '-c', 'import torch; print(torch.__version__)'],
        capture_output=True, text=True, encoding='utf-8', errors='replace',
        timeout=300)
    if r.returncode != 0:
        raise RuntimeError('import torch failed (needed only for the network '
                           'fits and the ladder):\n' + (r.stderr or r.stdout)
                           .strip()[-800:])
    return r.stdout.strip()


def cvapy_modules():
    for m in ['cva_run', 'cva_record', 'cva_report', 'cva_ladder', 'cva_gui']:
        importlib.import_module(m)


def sample_report():
    import numpy as np
    from cva_report import full_report
    d = np.loadtxt(HERE / 'bltimedatashort.txt')
    fs = 1.0 / (d[1, 0] - d[0, 0])
    out = HERE / 'results' / 'check_install'
    import contextlib
    import io
    with contextlib.redirect_stdout(io.StringIO()):
        full_report(d[:, 1:2], d[:, 2:], fs, out, label='check_install',
                    channel=0)
    pages = sorted(out.glob('*.png'))
    if not pages or not (out / 'tables.txt').exists():
        raise RuntimeError(f'no pages written to {out}')
    return f'{len(pages)} pages in {out}'


if __name__ == '__main__':
    print(f'CVApy installation check, folder {HERE}\n')
    step('Python', python_version)
    for mod in ['numpy', 'scipy', 'sklearn', 'h5py', 'matplotlib', 'joblib']:
        step(f'package {mod}', package(mod))
    step('PySide6 (Qt, for the GUI)', qt)
    step('PyTorch (separate process)', torch_in_child)
    step('CVApy modules import', cvapy_modules)
    step('report on bltimedatashort.txt', sample_report)
    print()
    if failures:
        print('FAILED: ' + ', '.join(failures))
        print('See "If something goes wrong" in docs/INSTALL_WINDOWS.md.')
        sys.exit(1)
    print('All checks passed. Start the GUI with:  python cva_gui.py')
