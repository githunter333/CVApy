#!/usr/bin/env python3
"""
cva_gui.py
==========
PySide6 desktop front end for the CVApy three-stage pipeline.

    conda activate cvapy
    python cva_gui.py

Layout
------
Left   : parameter panel (record, analysis window, CVA, clustering, modes)
Right  : one tab per figure, each with the standard Matplotlib toolbar
Bottom : log pane fed by the pipeline's own stdout, plus a progress bar

Workflow
--------
Choosing a record inspects it at once — header rows, delimiter, channel names
and units, whether there is a time column, whether an in/out sibling exists —
and fills the Record panel from what it finds. The record then loads in full
and appears as a time history and a spectral density.

The analysis window is chosen from the time history: drag across any panel,
type the times, or press Suggest. Run Pipeline applies the window and reuses
the already-parsed arrays rather than reading the files again.

See cva_record.py for the three record shapes this handles.

The pipeline runs on a QThread, so the window stays responsive during the
multi-minute CVA sweep. Figures are built on the GUI thread afterwards and
embedded with FigureCanvasQTAgg; the Matplotlib backend is Agg and
cva_plotting.set_show(False) is set, so no detached plot windows ever open.
"""
from __future__ import annotations

import signal
import sys
import traceback
from collections import deque
from dataclasses import replace
from pathlib import Path

import matplotlib

# Figures are embedded in our own canvases — never shown in their own window.
matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_qtagg import (
    FigureCanvasQTAgg,
    NavigationToolbar2QT,
)
from matplotlib.figure import Figure
from matplotlib.widgets import SpanSelector

from PySide6.QtCore import QObject, Qt, QThread, QTimer, Signal, Slot
from PySide6.QtGui import QAction, QFont
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QDialog, QDialogButtonBox,
    QDoubleSpinBox,
    QFileDialog, QFormLayout, QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout, QHeaderView, QLabel, QLineEdit, QMainWindow, QMessageBox,
    QPlainTextEdit, QProgressBar, QPushButton, QScrollArea, QSizePolicy,
    QSpinBox, QSplitter, QTableWidget, QTableWidgetItem, QTabWidget,
    QVBoxLayout, QWidget,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))

import cva_plotting

cva_plotting.set_show(False)          # the GUI owns every figure

import cva_record
from cva_record import RecordSpec, default_spec, sniff_record
from cva_mode_shapes import CVAModeShapes
from cva_phi_cluster import CVAPhiCluster
from cva_run import CVAConfig, CVARun

ROLES = ('Time', 'Excitation', 'Response', 'Ignore')

# What 'Suggest' is willing to spend on a sweep, in windows. Only a ceiling:
# a transient whose ringdown is shorter gets the shorter window.
SUGGEST_MAX_WINDOWS = 5000

plt.rcParams['figure.max_open_warning'] = 0

DEFAULT_RESULTS_ROOT = Path('/Users/nhunterjr/Documents/DEVONthink/CVA_Results')
if not DEFAULT_RESULTS_ROOT.parent.is_dir():      # some other computer
    DEFAULT_RESULTS_ROOT = Path.home() / 'CVA_Results'


# =============================================================================
# stdout -> line buffer
# =============================================================================

class _LineBuffer:
    """File-like object collecting completed lines for the GUI to drain.

    Deliberately holds no Qt objects. The CVA sweep prints from joblib
    worker threads, and emitting a Qt signal from a thread Qt did not create
    hangs the event loop — the GUI polls this buffer on a timer instead.
    deque.append / popleft are atomic, so no lock is needed.
    """

    def __init__(self, sink: deque):
        self._sink = sink
        self._buf = ''

    def write(self, text):
        self._buf += text
        while '\n' in self._buf:
            line, self._buf = self._buf.split('\n', 1)
            self._sink.append(line)

    def flush(self):
        if self._buf:
            self._sink.append(self._buf)
            self._buf = ''


# =============================================================================
# Worker — runs the pipeline off the GUI thread
# =============================================================================

class PipelineWorker(QObject):
    done     = Signal(object, object, object)   # run, clust, ms
    failed   = Signal(str)

    def __init__(self, params, existing=None, cache=None):
        super().__init__()
        self.p = params
        self.run_obj, self.clust_obj, self.ms_obj = existing or (None, None, None)
        self.cache = dict(cache) if cache else {}   # arrays read by the preview
        self.lines = deque()           # log lines, drained by the GUI timer
        self.status = (0, 'Starting …')      # (percent, stage text)
        self._stop = False

    def request_stop(self):
        """Cooperative stop — polled once per window during the sweep and between
        stages, so a long run gives up within a window rather than at the
        end of the stage."""
        self._stop = True

    def stop_requested(self):
        return self._stop

    def _set(self, pct, label):
        self.status = (pct, label)

    def _cva_progress(self, done, total, elapsed, eta):
        """Called from CVARun.run(), on joblib worker threads as well as
        this one — so it only writes an attribute. Maps the sweep onto
        5-55% of the bar."""
        self._set(5 + int(50.0 * done / max(1, total)),
                  f'Stage 1 — CVA sweep   {done}/{total}   '
                  f'({done/max(1, total):.0%})   elapsed {elapsed:.0f}s'
                  f'   eta {eta:.0f}s')

    @Slot()
    def execute(self):
        p = self.p
        saved_stdout = sys.stdout
        sys.stdout = _LineBuffer(self.lines)
        try:
            run, clust, ms = self.run_obj, self.clust_obj, self.ms_obj

            # ---------------- Stage 1: CVA ----------------
            if p['run_cva']:
                self._set(1, 'Stage 1 — reading record')
                print('--- Step 1: CVA Run ---')
                cfg = CVAConfig(
                    lags=p['lags'], tol=p['tol'], neighbors=p['neighbors'],
                    ranklock=p['ranklock'], eval_stride=p['eval_stride'],
                    fs=p['fs'], freq_min=p['freq_min'], freq_max=p['freq_max'],
                    sig_threshold_fraction=p['sig_threshold_fraction'],
                    sig_peak_mindist=p['sig_peak_mindist'],
                    neighbor_mode=p.get('neighbor_mode', 'shape'),
                    use_input=p.get('use_input', True))
                run = CVARun(cfg)
                if self.cache:
                    print('Reusing the record read for the preview')
                print(f'Record: {p["spec"].summary()}')
                run.load_record(p['spec'], cache=self.cache)
                self._set(3, 'Stage 1 — building database')
                run.build_database()
                run.run(n_jobs=p['n_jobs'], progress_cb=self._cva_progress,
                        stop_cb=self.stop_requested)
                self._set(55, 'Stage 1 — eigenvalue significance')
                run.eigenvalue_significance()
                if p['save_hdf5']:
                    run.save(str(p['h5_run']))
            elif run is None:
                self._set(0, 'Stage 1 — loading')
                print(f'--- Step 1: Loading {Path(p["h5_run"]).name} ---')
                run = CVARun.load(str(p['h5_run']))

            if self._stop:
                raise InterruptedError('Stopped after stage 1')

            # ---------------- Stage 2: clustering ----------------
            if p['run_cluster']:
                self._set(60, 'Stage 2 — clustering Phi')
                print('\n--- Step 2: Phi Clustering ---')
                clust = CVAPhiCluster(run, k_max=p['k_max'],
                                      n_pca_var=p['n_pca_var'],
                                      kmeans_rep=p['kmeans_rep'],
                                      f_min=p['f_min'], f_max=p['f_max'])
                clust.fit(n_clusters=p['n_clusters'])
                if p['save_hdf5']:
                    clust.save(str(p['h5_clust']))
            elif clust is None and Path(p['h5_clust']).exists():
                print(f'--- Step 2: Loading {Path(p["h5_clust"]).name} ---')
                clust = CVAPhiCluster.load(str(p['h5_clust']), run)

            if self._stop:
                raise InterruptedError('Stopped after stage 2')

            # ---------------- Stage 3: mode shapes ----------------
            if p['run_modes'] and clust is not None:
                self._set(85, 'Stage 3 — extracting mode shapes')
                print('\n--- Step 3: Mode Shape Extraction ---')
                ms = CVAModeShapes(run, clust, min_im_frac=p['min_im_frac'],
                                   f_min=p['f_min'], zeta_max=p['zeta_max'],
                                   n_modes_max=p['n_modes_max'])
                ms.extract()
                if p['save_hdf5']:
                    ms.save(str(p['h5_modes']))
            elif ms is None and clust is not None and Path(p['h5_modes']).exists():
                print(f'--- Step 3: Loading {Path(p["h5_modes"]).name} ---')
                ms = CVAModeShapes.load(str(p['h5_modes']), run, clust)

            self._set(100, 'Complete')
            sys.stdout.flush()
            self.done.emit(run, clust, ms)

        except InterruptedError as e:
            sys.stdout.flush()
            self.lines.append(f'\n*** {e} ***')
            self._set(0, 'Stopped')
            self.done.emit(self.run_obj, self.clust_obj, self.ms_obj)
        except Exception:
            sys.stdout.flush()
            self.failed.emit(traceback.format_exc())
        finally:
            sys.stdout = saved_stdout


# =============================================================================
# Preview worker — parses the record so its spectra can be plotted
# =============================================================================

class PreviewWorker(QObject):
    """Reads a record off the GUI thread and hands back a loaded CVARun.

    The run holds time / input / output arrays but no CVA results, which is
    all plot_spectral_density() needs. The parsed array comes back too, so
    the pipeline can skip a second np.loadtxt of the same file.
    """

    done   = Signal(object, object)      # run, {path: array}
    failed = Signal(str)

    def __init__(self, params, cache=None):
        super().__init__()
        self.p = params
        self.cache = dict(cache) if cache else {}
        self.lines = deque()
        self.status = (0, 'Reading record …')

    def request_stop(self):
        """np.loadtxt cannot be interrupted — stopping just means waiting."""

    @Slot()
    def execute(self):
        p = self.p
        saved_stdout = sys.stdout
        sys.stdout = _LineBuffer(self.lines)
        try:
            cfg = CVAConfig(
                lags=p['lags'], tol=p['tol'], neighbors=p['neighbors'],
                ranklock=p['ranklock'], eval_stride=p['eval_stride'],
                fs=p['fs'], freq_min=p['freq_min'], freq_max=p['freq_max'],
                sig_threshold_fraction=p['sig_threshold_fraction'],
                sig_peak_mindist=p['sig_peak_mindist'],
                    neighbor_mode=p.get('neighbor_mode', 'shape'),
                    use_input=p.get('use_input', True))
            run = CVARun(cfg)
            # The preview always reads the whole record: the time window is
            # chosen by looking at it, so it cannot be applied beforehand.
            spec = replace(p['spec'], t_start=None, t_end=None)
            print(f'Record: {spec.summary()}')
            run.load_record(spec, cache=self.cache)
            sys.stdout.flush()
            self.done.emit(run, self.cache)
        except Exception:
            sys.stdout.flush()
            self.failed.emit(traceback.format_exc())
        finally:
            sys.stdout = saved_stdout


class NonlinearWorker(QObject):
    """Runs the nonlinearity analyses (cva_report.analyze_all) off the GUI
    thread. Only arithmetic happens here; the pages are drawn afterwards on
    the GUI thread, where matplotlib figures have to be made."""

    done   = Signal(object, str)         # results dict, tables text
    failed = Signal(str)

    def __init__(self, inputd, datout, fs, time, kw):
        super().__init__()
        self.args = (inputd, datout, fs)
        self.time = time
        self.kw = kw
        self.lines = deque()
        self.status = (0, 'Nonlinearity analysis …')
        self._stop = False

    def request_stop(self):
        """Honoured between steps; a step in progress runs to its end."""
        self._stop = True

    @Slot()
    def execute(self):
        from cva_report import analyze_all
        try:
            def progress(pct, name):
                self.status = (pct, f'Nonlinearity analysis — {name} …')
            res, text = analyze_all(*self.args, time=self.time,
                                    progress=progress,
                                    stop=lambda: self._stop, **self.kw)
            self.done.emit(res, text)
        except Exception:
            self.failed.emit(traceback.format_exc())


class NetworkWorker(QObject):
    """Fits the neural network in a separate process (cva_nn_run), then
    builds a run from its local models and takes that through the same
    clustering and mode-shape stages as the sweep."""

    # run, clust, ms, and the same three for the slow model of a pair
    done   = Signal(object, object, object, object)
    failed = Signal(str)
    NN_ZETA_MAX = 0.05

    def __init__(self, time, inputd, datout, fs, params, settings, template):
        super().__init__()
        self.data = (time, inputd, datout, fs)
        self.p, self.settings, self.template = params, settings, template
        self.lines = deque()
        self.status = (0, 'Network fit …')
        self._stop = False
        # a pair is two fits one after the other: each gets half the bar
        self._pair = int(settings.get('slow_decimate', 0)) > 1
        self._second = False

    def _fit_status(self, pct, text):
        if self._pair:
            pct = pct // 2 + (41 if self._second else 0)
            text = text.replace('Network', 'Network, slow model'
                                if self._second else 'Network, first model')
        self.status = (pct, text)

    def request_stop(self):
        self._stop = True

    def _line(self, line):
        self.lines.append(line)
        low = line.strip()
        if low.startswith('Pair of models, second'):
            self._second = True
        if low.startswith('epoch'):
            try:
                ep = int(low.split()[1].rstrip(':'))
                n = max(1, int(self.settings['epochs']))
                self._fit_status(
                    2 + int(43 * ep / n),
                    f'Network — one-step training, epoch {ep}/{n}')
            except (ValueError, IndexError):
                pass
        elif low.startswith('tune epoch'):
            try:
                ep = int(low.split()[2].rstrip(',:'))
                n = max(1, int(self.settings['tune_epochs']))
                self._fit_status(
                    45 + int(35 * min(ep, n) / n),
                    f'Network — tuning over {self.settings["steps"]} '
                    f'steps, epoch {ep}/{n}')
            except (ValueError, IndexError):
                pass
        elif low.startswith('linearising'):
            self._fit_status(82, 'Network — local models at each window')

    def _stages(self, res, time, inputd, datout, fs, name, pct):
        """A run from one model's result, taken through the clustering
        and mode-shape stages. The frequency limits are kept below that
        model's half sample rate."""
        from dataclasses import replace
        from cva_nn_run import NetworkRun
        p, tpl = self.p, self.template
        self.status = (pct, f'{name} — building the run')
        cfg = replace(tpl.cfg)
        cfg.freq_max = min(cfg.freq_max or fs / 2.0, fs / 2.0)
        f_max = min(p['f_max'], fs / 2.0)
        run = NetworkRun.from_result(
            res, time, inputd, datout, fs, base_cfg=cfg,
            in_names=tpl.in_names, out_names=tpl.out_names,
            spec=tpl.spec, meta=tpl.meta)
        run.eigenvalue_significance()
        self.status = (pct + 2, f'{name} — tracking modes')
        print(f'\n--- {name}: clustering and mode tracking ---')
        # The network's local model keeps every pole of its companion
        # form. The heavily damped ones are not modes of the structure,
        # and split into "modal" responses they are large and cancel
        # each other, so only lightly damped poles are tracked.
        print(f'Tracking poles with damping below '
              f'{100 * self.NN_ZETA_MAX:.0f}% of critical')
        clust = CVAPhiCluster(run, k_max=p['k_max'],
                              n_pca_var=p['n_pca_var'],
                              kmeans_rep=p['kmeans_rep'],
                              f_min=p['f_min'], f_max=f_max,
                              zeta_max=self.NN_ZETA_MAX)
        clust.fit(n_clusters=p['n_clusters'])
        self.status = (pct + 5, f'{name} — mode shapes')
        print(f'\n--- {name}: mode shapes ---')
        ms = CVAModeShapes(run, clust, min_im_frac=p['min_im_frac'],
                           f_min=p['f_min'], zeta_max=p['zeta_max'],
                           n_modes_max=p['n_modes_max'])
        ms.extract()
        return run, clust, ms

    @Slot()
    def execute(self):
        from cva_nn_run import decimated, fit_in_subprocess, split_pair
        time, inputd, datout, fs = self.data
        saved_stdout = sys.stdout
        try:
            res = fit_in_subprocess(inputd, datout, fs, on_line=self._line,
                                    stop=lambda: self._stop, **self.settings)
            res, res_slow = split_pair(res)
            sys.stdout = _LineBuffer(self.lines)
            run, clust, ms = self._stages(res, time, inputd, datout, fs,
                                          'Network', 86)
            slow = None
            if res_slow is not None:
                q = int(res_slow['decimate'])
                td, ud, yd = decimated(time, inputd, datout, q,
                                       int(res_slow['trim']),
                                       int(res_slow['lead']))
                slow = self._stages(res_slow, td, ud, yd, fs / q,
                                    'Network, slow model', 93)
            self.status = (100, 'Complete')
            sys.stdout.flush()
            self.done.emit(run, clust, ms, slow)
        except InterruptedError as e:
            self.lines.append(f'\n*** {e} ***')
            self.status = (0, 'Stopped')
            self.done.emit(None, None, None, None)
        except Exception:
            try:
                sys.stdout.flush()
            except Exception:
                pass
            self.failed.emit(traceback.format_exc())
        finally:
            sys.stdout = saved_stdout


class LadderWorker(QObject):
    """Fits the ladder of models (cva_ladder) in a separate process and
    finds the poles its runs agree on."""

    done   = Signal(object)              # dict: lad, con, trk, title, names
    failed = Signal(str)

    def __init__(self, time, inputd, datout, fs, settings, agree, title,
                 names, n_runs):
        super().__init__()
        self.data = (time, inputd, datout, fs)
        self.settings, self.agree = settings, agree
        self.title, self.names, self.n_runs = title, names, max(1, n_runs)
        self.lines = deque()
        self.status = (0, 'Ladder …')
        self._stop = False
        self._seen = 0

    def request_stop(self):
        self._stop = True

    def _line(self, line):
        self.lines.append(line)
        if line.strip().startswith('rung'):
            self._seen += 1
            self.status = (min(95, int(95 * self._seen / self.n_runs)),
                           f'Ladder — run {self._seen} of {self.n_runs}')

    @Slot()
    def execute(self):
        from cva_ladder import (consensus, describe, ladder_in_subprocess,
                                tracks)
        time, inputd, datout, fs = self.data
        try:
            lad = ladder_in_subprocess(inputd, datout, fs, on_line=self._line,
                                       stop=lambda: self._stop, time=time,
                                       **self.settings)
            self.status = (97, 'Ladder — agreement between the runs')
            con = consensus(lad, **self.agree)
            trk = tracks(con)
            self.lines.extend(describe(lad, trk))
            # frequency against amplitude, and coupling between the modes
            amp = None
            if trk:
                try:
                    from cva_coupling import (amplitude_and_coupling,
                                              describe_amplitude)
                    self.status = (98, 'Ladder — amplitude and coupling')
                    amp = amplitude_and_coupling(time, datout, fs, lad, trk,
                                                 u=inputd)
                    self.lines.extend(describe_amplitude(amp))
                except Exception:
                    self.lines.append('[ladder] amplitude and coupling '
                                      'failed:\n' + traceback.format_exc())
            self.status = (100, 'Complete')
            self.done.emit(dict(lad=lad, con=con, trk=trk, title=self.title,
                                names=self.names, amp=amp))
        except InterruptedError as e:
            self.lines.append(f'\n*** {e} ***')
            self.status = (0, 'Stopped')
            self.done.emit(None)
        except Exception:
            self.failed.emit(traceback.format_exc())


class LadderDialog(QDialog):
    """Settings for the ladder of models."""

    def __init__(self, parent, n_samples, fs, measured_input=True,
                 n_free=None):
        """n_free: samples left once the excitation has stopped, which is
        the window of a responses-only ladder."""
        super().__init__(parent)
        self.setWindowTitle('Ladder of Models')
        self._n_all, self._fs = n_samples, fs
        self._n_free = n_samples if n_free is None else n_free
        lay = QVBoxLayout(self)
        note = QLabel(
            'The analysis window is fitted at the full sample rate and at '
            'each halving of it, with a few lags. Each rate keeps only the '
            'poles with a moderate number of samples per cycle, and the '
            'page shows the poles that the runs agree on in frequency and '
            'shape, along time. No lags or sample rate need be chosen for '
            'the record.')
        note.setWordWrap(True)
        lay.addWidget(note)
        f = QFormLayout()
        self.lags = QLineEdit('3, 4')
        self.lags.setToolTip('Lag counts fitted at every sample rate.')
        self.window = QSpinBox()
        self.window.setRange(40, 100000)
        self.window.setValue(240)
        self.window.setToolTip(
            'Samples in the sliding window at every rate, so the window of '
            'a slow rate is long in time. A rate is used only if the '
            'record holds four windows at it.')
        self.pc_lo = QDoubleSpinBox()
        self.pc_lo.setRange(2.5, 50)
        self.pc_lo.setValue(5)
        self.pc_hi = QDoubleSpinBox()
        self.pc_hi.setRange(6, 400)
        self.pc_hi.setValue(20)
        self.times = QSpinBox()
        self.times.setRange(10, 1000)
        self.times.setValue(80)
        self.tol = QDoubleSpinBox()
        self.tol.setRange(0.1, 20)
        self.tol.setValue(3)
        self.tol.setSuffix(' %')
        self.mac = QDoubleSpinBox()
        self.mac.setRange(0, 1)
        self.mac.setSingleStep(0.05)
        self.mac.setValue(0.7)
        self.free = QCheckBox('responses only (free decay, no input)')
        self.free.setToolTip(
            'Models of the responses alone, fitted from after the '
            'excitation has stopped.')
        self.net = QCheckBox('network at each rate (slow; needs PyTorch)')
        self.net.setToolTip(
            'Fit the network once at each rate, with errors weighed by '
            'level, and read its secant model over the window, in place '
            'of a linear fit to each window. About a minute for ten runs '
            'of a few thousand samples.')
        self.epochs = QSpinBox()
        self.epochs.setRange(5, 2000)
        self.epochs.setValue(120)
        f.addRow('lags at each rate', self.lags)
        f.addRow('window (samples)', self.window)
        f.addRow('fewest samples per cycle', self.pc_lo)
        f.addRow('most samples per cycle', self.pc_hi)
        f.addRow('times along the record', self.times)
        f.addRow('same pole: frequency within', self.tol)
        f.addRow('same pole: shape agreement (MAC)', self.mac)
        f.addRow(self.free)
        f.addRow(self.net)
        f.addRow('network training epochs', self.epochs)
        lay.addLayout(f)
        self.cost = QLabel()
        self.cost.setWordWrap(True)
        lay.addWidget(self.cost)
        if not measured_input:
            self.free.setChecked(True)
            self.free.setEnabled(False)
        self.epochs.setEnabled(False)
        self.net.toggled.connect(self.epochs.setEnabled)
        self.free.toggled.connect(self._refresh)
        for w in (self.window, self.pc_lo, self.pc_hi):
            w.valueChanged.connect(self._refresh)
        self.lags.textChanged.connect(self._refresh)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.button(QDialogButtonBox.Ok).setText('Run')
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        self._ok = bb.button(QDialogButtonBox.Ok)
        lay.addWidget(bb)
        self._refresh()

    @property
    def _n(self):
        return self._n_free if self.free.isChecked() else self._n_all

    def lag_counts(self):
        """The lag counts typed; raises ValueError if they cannot be read."""
        out = sorted({int(v) for v in
                      self.lags.text().replace(',', ' ').split()})
        if not out or min(out) < 2 or max(out) > 64:
            raise ValueError('lags must be whole numbers from 2 to 64')
        return tuple(out)

    def factors(self):
        from cva_ladder import rung_factors
        return rung_factors(self._n, self.lag_counts(), self.window.value())

    def _refresh(self, *_):
        try:
            q = self.factors()
        except ValueError as e:
            self.cost.setText(str(e))
            self._ok.setEnabled(False)
            return
        if not q:
            self.cost.setText(
                f'The window ({self._n} samples) is too short for four '
                f'windows of {self.window.value()} samples.')
            self._ok.setEnabled(False)
            return
        self._ok.setEnabled(True)
        rates = ', '.join(f'{self._fs / v:g}' for v in q)
        lo = self._fs / q[-1] / self.pc_hi.value()
        hi = self._fs / q[0] / 2.5
        self.cost.setText(
            f'{len(q)} rates: {rates} Hz, {len(self.lag_counts())} lag '
            f'counts each. Modes from about {lo:.3g} to {hi:.4g} Hz can be '
            f'found; a slower mode needs a longer window.')

    def settings(self):
        """(settings for ladder(), settings for consensus(), responses
        only, number of runs)."""
        lags = self.lag_counts()
        st = dict(lags=lags, window=self.window.value(),
                  per_cycle=(self.pc_lo.value(), self.pc_hi.value()),
                  n_times=self.times.value(), network=self.net.isChecked())
        if st['network']:
            st['epochs'] = self.epochs.value()
        agree = dict(tol=self.tol.value() / 100.0, mac_min=self.mac.value())
        return (st, agree, self.free.isChecked(),
                len(self.factors()) * len(lags))


class NetworkDialog(QDialog):
    """Settings for the neural network fit."""

    def __init__(self, parent, n_samples, fs, neighbors, eval_stride,
                 transient=False, measured_input=True):
        super().__init__(parent)
        self.setWindowTitle('Fit Network')
        self._n, self._fs = n_samples, fs
        lay = QVBoxLayout(self)
        note = QLabel(
            'One network is fitted to the analysis window: a linear model '
            'plus a small network on what it leaves. It is trained on '
            'one-step error, then tuned on the error over a short run of '
            'its own predictions. Its local models at each window then go '
            'through the same plots as the sweep, in tabs marked NN.')
        note.setWordWrap(True)
        lay.addWidget(note)
        f = QFormLayout()
        self.kind = QComboBox()
        self.kind.addItems(['Random: fit the first part, test on the rest',
                            'Transient: fit the whole window'])
        self.kind.setToolTip(
            'A transient has no second part like the first to test on, so '
            'all of it is fitted. The test shown is one free run from the '
            'first samples to the end, and the errors are errors on fitted '
            'data.')
        self.free = QCheckBox('responses only (free decay, no input)')
        self.free.setToolTip(
            'The model predicts the next response from the past responses '
            'alone. For a ringdown after an impact that was not measured. '
            'The fit starts after the impact.')
        self._random = (int(neighbors),
                        max(int(eval_stride), int(neighbors) // 4, 1,
                            int(np.ceil(n_samples / 2000))))

        def spin(val, lo, hi, tip):
            w = QSpinBox()
            w.setRange(lo, hi)
            w.setValue(val)
            w.setToolTip(tip)
            return w
        self.lags = spin(8, 2, 64, 'Response samples the model sees. The '
                         'local model has lags x responses eigenvalues.')
        self.far = QLineEdit()
        self.far.setPlaceholderText('none; for example 13, 25')
        self.far.setToolTip(
            'Samples back, beyond the adjacent lags, that the model also '
            'sees. For a slow mode beside a fast one: 3 lags and far lags '
            '13, 25 reach half a cycle of a mode with 50 samples per cycle, '
            'with 5 coefficients per response instead of 25. Fewer '
            'coefficients leave more of a modulation to the network.')
        self.steps = spin(10, 1, 50, 'Length of the run the network is '
                          'tuned over. 1 = one-step training only. Keep it '
                          'short: 5 to 10.')
        self.epochs = spin(120, 1, 2000, 'Passes over the data in the '
                           'one-step training.')
        self.tune_epochs = spin(30, 1, 500, 'Passes over the data in the '
                                'tuning.')
        self.fit_pct = QDoubleSpinBox()
        self.fit_pct.setRange(10.0, 100.0)
        self.fit_pct.setValue(67.0)
        self.fit_pct.setSuffix(' %')
        self.fit_pct.setToolTip('Share of the window, from its start, the '
                                'network is fitted to. The free-run error '
                                'is measured on the rest.')
        self.average = spin(int(neighbors), 16, 1000000,
                            'Samples each local model is read from. Starts '
                            'at the sweep\'s neighbors, which makes the two '
                            'comparable.')
        self.reading = QComboBox()
        self.reading.addItems(['secant: linear fit to the network there',
                               'tangent: the network\'s slopes, averaged'])
        self.reading.setToolTip(
            'Secant: a linear model fitted to the network\'s predictions '
            'over the span. Its poles are the frequencies the response '
            'oscillates at, as a model fitted to that window gives. '
            'Tangent: the network\'s slopes averaged over the span, which '
            'overstates a shift of frequency with amplitude (about twofold '
            'for a cubic spring).')
        self.stride = spin(self._random[1], 1, 1000000, 'Samples between '
                           'local models.')
        self.skip = spin(10, 0, 100000, 'Responses only: samples left out '
                         'after the excitation ends (or after the assumed '
                         'impulse), so that the fit starts in the free '
                         'decay. Raise it if the impact lasts longer.')
        f.addRow('record', self.kind)
        f.addRow('', self.free)
        f.addRow('start after the impact by (samples)', self.skip)
        self.skip.setEnabled(False)
        self.free.toggled.connect(self.skip.setEnabled)
        f.addRow('lags', self.lags)
        f.addRow('far lags (samples back)', self.far)
        self.pair = QCheckBox('pair: a second model on a decimated copy')
        self.pair.setToolTip(
            'For a slow mode beside a fast one. Give the first model few '
            'lags (about 3): it follows the fast mode and how that mode '
            'moves within the slow cycle. The second model is the same fit '
            'on a decimated copy and gives the slow mode, its drift and '
            'its harmonics. Its pages are in tabs marked NN slow. With a '
            'measured input it is given the input half its lags ahead, '
            'which a model of filtered and thinned samples needs to be '
            'stable.')
        self.slow_q = spin(4, 2, 512, 'Decimation of the copy. Aim for '
                           'about 12 samples per cycle of the slow mode.')
        self.slow_lags = spin(16, 2, 64, 'Lags of the second model. About '
                              '16; a few are not enough for it.')
        f.addRow('', self.pair)
        f.addRow('second model: decimate by', self.slow_q)
        f.addRow('second model: lags', self.slow_lags)
        for w in (self.slow_q, self.slow_lags):
            w.setEnabled(False)
            self.pair.toggled.connect(w.setEnabled)
        f.addRow('tune over (steps)', self.steps)
        f.addRow('training epochs', self.epochs)
        f.addRow('tuning epochs', self.tune_epochs)
        f.addRow('fit to the first', self.fit_pct)
        f.addRow('local model over (samples)', self.average)
        f.addRow('local model read as', self.reading)
        f.addRow('stride between local models', self.stride)
        lay.addLayout(f)
        self.cost = QLabel()
        self.cost.setWordWrap(True)
        lay.addWidget(self.cost)
        for w in (self.epochs, self.tune_epochs, self.steps, self.stride,
                  self.slow_q):
            w.valueChanged.connect(self._refresh)
        self.pair.toggled.connect(self._refresh)
        self.fit_pct.valueChanged.connect(self._refresh)
        self.kind.currentIndexChanged.connect(self._kind_changed)
        if not measured_input:
            # the record has no excitation channel, so there is no choice
            self.free.setChecked(True)
            self.free.setEnabled(False)
        if transient or not measured_input:
            self.kind.setCurrentIndex(1)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.button(QDialogButtonBox.Ok).setText('Fit')
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)
        self._refresh()

    def _kind_changed(self, *_):
        """A transient changes along its length, so its local models are
        taken over short spans; a random record uses the sweep's."""
        tr = self.kind.currentIndex() == 1
        self.fit_pct.setEnabled(not tr)
        self.fit_pct.setValue(100.0 if tr else 67.0)
        if tr:
            self.average.setValue(max(16, min(self._random[0],
                                              self._n // 10)))
            self.stride.setValue(max(1, self._n // 200))
        else:
            self.average.setValue(self._random[0])
            self.stride.setValue(self._random[1])
        self._refresh()

    def _refresh(self, *_):
        n_fit = self._n * self.fit_pct.value() / 100.0
        # about 1.5 s per epoch per 100 000 samples for the one-step
        # training, and that times the run length for the tuning (measured
        # on six responses, one thread)
        unit = 1.5 * n_fit / 1e5
        steps = self.steps.value()
        sec = unit * self.epochs.value()
        if steps > 1:
            sec += unit * self.tune_epochs.value() * 0.65 * steps / 2
        n_win = self._n // max(1, self.stride.value())
        second = ''
        if self.pair.isChecked():
            q = self.slow_q.value()
            sec *= 1 + 1 / q
            fs2 = self._fs / q
            second = (f' Second model at {fs2:g} Hz, {self._n // q} samples: '
                      f'12 samples per cycle at {fs2 / 12:.3g} Hz, nothing '
                      f'above {fs2 / 2:g} Hz.')
        self.cost.setText(
            f'{self._n} samples in the window, {n_fit / self._fs:.1f} s '
            f'fitted, {n_win} local models. Rough time: '
            f'{max(sec, 5) / 60:.0f} to {max(2 * sec, 10) / 60:.0f} min.'
            + second)

    def far_lags(self):
        """The far lags typed in, as whole numbers; text that is not a
        number is left out."""
        out = []
        for part in self.far.text().replace(';', ',').replace(' ', ',') \
                .split(','):
            if part.strip().isdigit() and int(part) > self.lags.value():
                out.append(int(part))
        return sorted(set(out))

    def settings(self):
        return dict(lags=self.lags.value(), far_lags=self.far_lags(),
                    steps=self.steps.value(),
                    epochs=self.epochs.value(),
                    tune_epochs=self.tune_epochs.value(),
                    fit_fraction=self.fit_pct.value() / 100.0,
                    average=self.average.value(),
                    reading=('secant' if self.reading.currentIndex() == 0
                             else 'tangent'),
                    stride=self.stride.value(),
                    transient=self.kind.currentIndex() == 1,
                    response_only=self.free.isChecked(),
                    skip=self.skip.value(),
                    slow_decimate=(self.slow_q.value()
                                   if self.pair.isChecked() else 0),
                    slow_lags=self.slow_lags.value())


# =============================================================================
# Figure tab
# =============================================================================

def add_grids(fig):
    """Light gridlines on every panel that has none. Left alone: images and
    colour maps, colour bars, panels with no ticks, and a second scale laid
    over a panel (its lines would not match the first scale's)."""
    seen = []
    for ax in fig.axes:
        box = tuple(np.round(ax.get_position().bounds, 4))
        twin, _ = box in seen, seen.append(box)
        if (twin or ax.images or ax.get_label() == '<colorbar>'
                or getattr(ax, 'name', '') != 'rectilinear'
                or any(type(c).__name__ in ('QuadMesh', 'PolyQuadMesh')
                       for c in ax.collections)
                or not len(ax.get_xticks()) or not len(ax.get_yticks())):
            continue
        if not any(g.get_visible() for g in ax.get_xgridlines()):
            ax.grid(True, axis='x', which='major', alpha=0.3)
        if not any(g.get_visible() for g in ax.get_ygridlines()):
            ax.grid(True, axis='y', which='major', alpha=0.3)
        ax.set_axisbelow(True)


def _texts(fig, r):
    """(suptitle box or None, [(axes, title, title box, axes box)])."""
    sup = getattr(fig, '_suptitle', None)
    sup = sup.get_window_extent(r) if sup is not None and sup.get_text() \
        else None
    out = []
    for ax in fig.axes:
        if ax.get_label() == '<colorbar>' or not ax.title.get_text():
            continue
        out.append((ax, ax.title, ax.title.get_window_extent(r),
                    ax.get_window_extent(r)))
    return sup, out


def fit_titles(fig):
    """Keep the words on a page from running into each other: a panel title
    wider than its panel is wrapped, crowded tick labels along the bottom
    are slanted, the panels are moved down until the page title clears them, and the rows are spread until a panel's title
    clears the labels of the panel above. A page that manages its own
    layout (constrained) is left alone."""
    import textwrap
    try:
        if fig.get_layout_engine() is not None and \
                not fig.get_layout_engine().adjust_compatible:
            return
        r = fig.canvas.get_renderer()
        # 1. wrap the wide titles
        for ax, ti, tb, ab in _texts(fig, r)[1]:
            room = 1.08 * ab.width
            if tb.width > room and ab.width > 0:
                lines = ti.get_text().split('\n')
                n = max(int(max(map(len, lines)) * room / tb.width), 12)
                ti.set_text(textwrap.fill(' '.join(lines), n))
        # tick labels along the bottom that run into each other: slanted
        for ax in fig.axes:
            lab = [l for l in ax.get_xticklabels()
                   if l.get_visible() and l.get_text()]
            box = [l.get_window_extent(r) for l in lab]
            if any(a.x1 > b.x0 + 1 and a.x0 < b.x0
                   for a, b in zip(box, box[1:])) \
                    and not any(l.get_rotation() for l in lab):
                for l in lab:
                    l.set_rotation(45)
                    l.set_ha('right')
        # 2. rows apart, 3. everything below the page title
        pad = 0.012 * fig.bbox.height
        for _ in range(8):
            sup, items = _texts(fig, r)
            if not items:
                return
            sp = fig.subplotpars
            clash = False
            for ax, ti, tb, ab in items:
                for other in fig.axes:
                    if other is ax or other.get_label() == '<colorbar>':
                        continue
                    ob = other.get_tightbbox(r)
                    if ob is not None and ob.y0 >= ab.y1 - 1 \
                            and tb.overlaps(ob) and tb.y1 > ob.y0 + 1:
                        clash = True
            top = max(tb.y1 for _, _, tb, _ in items)
            low = sup is not None and top > sup.y0 - pad
            if not clash and not low:
                return
            kw = {}
            if clash:
                kw['hspace'] = (sp.hspace or 0.2) * 1.3 + 0.05
            if low:
                kw['top'] = max(sp.top - (top - sup.y0 + pad)
                                / fig.bbox.height, 0.5)
            fig.subplots_adjust(**kw)
    except Exception:              # a layout is never worth a lost page
        pass


class FigureTab(QWidget):
    """One figure with its toolbar. A figure taller than it is wide (a page
    with many rows of panels) keeps its proportions and scrolls; any other
    figure fills the tab."""

    WHEEL = 1.25                  # zoom per step of the wheel
    _windows = []                 # panels opened on their own, kept alive

    def __init__(self, fig: Figure, parent=None, popped=False,
                 on_click=None):
        """on_click: called with each single click on the figure; it
        returns True when it has changed the figure, which is redrawn."""
        super().__init__(parent)
        self.fig = fig
        self._on_click = on_click
        add_grids(fig)
        fit_titles(fig)
        w, h = fig.get_size_inches()
        self._aspect = float(h) / float(w)
        self._size = (float(w), float(h))
        self.canvas = canvas = FigureCanvasQTAgg(fig)
        canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.toolbar = toolbar = NavigationToolbar2QT(canvas, self)
        hint = QLabel('wheel: zoom at the cursor (hold x or y for one '
                      'direction)' + ('' if popped else
                                      '  ·  double-click a panel: open it '
                                      'in its own window'))
        hint.setStyleSheet('color: gray; font-size: 11px;')
        toolbar.addWidget(hint)
        # keys reach the figure once the mouse is over it
        canvas.setFocusPolicy(Qt.StrongFocus)
        canvas.mpl_connect('figure_enter_event',
                           lambda e: canvas.setFocus())
        canvas.mpl_connect('scroll_event', self._on_wheel)
        if not popped:
            canvas.mpl_connect('button_press_event', self._on_press)
        self.scroll = QScrollArea(self)
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QFrame.NoFrame)
        self.scroll.setWidget(canvas)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(toolbar)
        lay.addWidget(self.scroll)
        canvas.draw_idle()

    def _fit(self):
        """Size the canvas, and set the figure's resolution so that it keeps
        the size in inches it was laid out for. Text and panels then scale
        with the window together, as on the saved page; otherwise a figure
        laid out 14 inches wide and shown in a narrower tab has text too
        large for its panels, and labels run into each other."""
        bar = self.scroll.verticalScrollBar().sizeHint().width()
        if self._aspect > 1.0:
            width = max(self.width() - bar, 200)
            self.canvas.setMinimumHeight(int(width * self._aspect))
            dpi = width / self._size[0]
        else:
            width = max(self.width(), 200)
            height = max(self.scroll.height(), 150)
            dpi = min(width / self._size[0], height / self._size[1])
        ratio = getattr(self.canvas, 'device_pixel_ratio', 1) or 1
        try:
            self.fig._original_dpi = dpi
            self.fig._set_dpi(dpi * ratio, forward=False)
        except AttributeError:               # other Matplotlib versions
            self.fig.set_dpi(dpi * ratio)
        self.canvas.draw_idle()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._fit()

    def showEvent(self, event):
        super().showEvent(event)
        self._fit()

    # ------------------------------------------------------------------
    # zooming
    # ------------------------------------------------------------------
    def _on_wheel(self, event):
        """Zoom the panel under the cursor, about the cursor. Holding x or
        y zooms that direction alone. On a page that scrolls, the wheel
        scrolls the page unless Ctrl (or Cmd) is held."""
        keys = set((event.key or '').replace('cmd', 'ctrl').split('+'))
        if self._aspect > 1.0 and not keys & {'ctrl', 'control', 'super'}:
            bar = self.scroll.verticalScrollBar()
            bar.setValue(bar.value() - int(event.step * 60))
            return
        ax = event.inaxes
        if ax is None or event.xdata is None or not ax.get_navigate():
            return
        if self.toolbar._nav_stack() is None:
            self.toolbar.push_current()          # so that Home goes back
        scale = self.WHEEL ** (-event.step)      # wheel up: zoom in
        do_x, do_y = 'y' not in keys, 'x' not in keys
        if not (do_x or do_y):
            do_x = do_y = True
        for on, axis, at, get, put in (
                (do_x, ax.xaxis, event.xdata, ax.get_xlim, ax.set_xlim),
                (do_y, ax.yaxis, event.ydata, ax.get_ylim, ax.set_ylim)):
            if not on:
                continue
            tr = axis.get_transform()            # a log axis zooms in log
            lo, hi = tr.transform(np.array(get(), float))
            c = float(tr.transform(np.array([at], float))[0])
            if not np.all(np.isfinite([lo, hi, c])):
                continue
            new = tr.inverted().transform(
                np.array([c + (lo - c) * scale, c + (hi - c) * scale]))
            if np.all(np.isfinite(new)) and new[0] != new[1]:
                put(new[0], new[1])
        self.toolbar.push_current()
        self.canvas.draw_idle()

    def _on_press(self, event):
        if event.dblclick and event.inaxes is not None:
            self.pop_out(event.inaxes)
        elif self._on_click is not None and event.button == 1:
            try:
                if self._on_click(event):
                    self.canvas.draw_idle()
            except Exception:
                traceback.print_exc()

    def pop_out(self, ax):
        """Open one panel alone in a window of its own, to be sized and
        zoomed freely. The page keeps its panel; the window holds a copy
        as the panel stands now."""
        import pickle
        try:
            k = self.fig.axes.index(ax)
            fig = pickle.loads(pickle.dumps(self.fig))
        except Exception as e:
            QMessageBox.information(self, 'Panel',
                                    f'This panel cannot be opened on its '
                                    f'own ({type(e).__name__}).')
            return None
        target = fig.axes[k]
        # a colour bar is an axes of its own: take the bar of whichever
        # panel was clicked, bar or picture
        bars = {}
        for a in fig.axes:
            for im in list(a.images) + list(a.collections):
                cb = getattr(im, 'colorbar', None)
                if cb is not None:
                    bars[cb.ax] = a
        if target in bars:
            target = bars[target]
        bar = next((b for b, a in bars.items() if a is target), None)
        box = target.get_position().bounds
        keep = [target] + ([bar] if bar is not None else [])
        # an axes drawn over the panel (a second scale) goes with it
        keep += [a for a in fig.axes if a not in keep and a not in bars
                 and np.allclose(a.get_position().bounds, box, atol=1e-6)]
        for a in list(fig.axes):
            if a not in keep:
                a.remove()
        try:
            fig.set_layout_engine('none')
        except Exception:
            pass
        fig.set_size_inches(11, 7)
        place = [0.09, 0.11, 0.78 if bar is not None else 0.87, 0.78]
        for a in keep:
            if a is bar:
                a.set_position([0.90, 0.11, 0.025, 0.78])
            else:
                a.set_position(place)
        # a panel that shared its scale with the one below had no labels
        target.tick_params(labelbottom=True, labelleft=True)
        if not target.get_xlabel():
            for other in self.fig.axes:
                if other is not ax and other.get_xlabel() and \
                        ax in other.get_shared_x_axes().get_siblings(other):
                    target.set_xlabel(other.get_xlabel())
                    break
        win = QWidget(None, Qt.Window)
        win.setAttribute(Qt.WA_DeleteOnClose)
        head = (fig._suptitle.get_text().split('\n')[0]
                if fig._suptitle else '')
        win.setWindowTitle((target.get_title().split('\n')[0] or 'Panel')
                           + (f' — {head}' if head else ''))
        lay = QVBoxLayout(win)
        lay.setContentsMargins(0, 0, 0, 0)
        tab = FigureTab(fig, win, popped=True)
        lay.addWidget(tab)
        win.resize(1100, 760)
        FigureTab._windows.append(win)
        win.destroyed.connect(
            lambda *_: win in FigureTab._windows
            and FigureTab._windows.remove(win))
        win.show()
        win.raise_()
        return win


# =============================================================================
# Spectra file dialog
# =============================================================================

class SpectraDialog(QDialog):
    """Choose a file of stored spectra and say which variable is what.

    The coherent / non-coherent / out-of-band split can be formed from
    frequency responses, cross-spectra and coherence when the time
    histories were not kept (cva_spectra.analyze_spectra). The dialog
    guesses the roles from names and shapes; the user corrects them."""

    NONE = '(none)'

    def __init__(self, parent=None, start_dir=''):
        super().__init__(parent)
        import cva_spectra_file as sf
        self.sf = sf
        self.setWindowTitle('Analyse a spectra file')
        self.setMinimumWidth(640)
        self.arrays, self.texts = {}, {}
        self._start = start_dir or str(Path.home())

        lay = QVBoxLayout(self)
        intro = QLabel(
            'For a test where only spectra were kept. Needs the response '
            'spectral density and a way to the coherence: the coherence '
            'itself, or frequency responses with the input cross-spectral '
            'matrix. Frequency responses alone are not enough.')
        intro.setWordWrap(True)
        lay.addWidget(intro)

        row = QHBoxLayout()
        self.path = QLineEdit()
        self.path.setPlaceholderText('a MATLAB .mat or NumPy .npz file …')
        self.path.editingFinished.connect(self._load)
        browse = QPushButton('Browse …')
        browse.clicked.connect(self._browse)
        row.addWidget(self.path)
        row.addWidget(browse)
        lay.addLayout(row)

        self.info = QLabel('— no file —')
        self.info.setStyleSheet('color: #666;')
        self.info.setWordWrap(True)
        lay.addWidget(self.info)

        form = QFormLayout()
        self.combos = {}
        for role in sf.ROLES:
            c = QComboBox()
            c.currentIndexChanged.connect(self._changed)
            self.combos[role] = c
            form.addRow(sf.ROLE_LABELS[role], c)
        self.n_avg = QSpinBox()
        self.n_avg.setRange(0, 1000000)
        self.n_avg.setSpecialValueText('not known')
        self.n_avg.setToolTip('Averages behind the spectra. With few '
                              'averages per input the coherence reads '
                              'high; give it and the table says so.')
        form.addRow('Number of averages', self.n_avg)
        self.label = QLineEdit()
        form.addRow('Label', self.label)
        lay.addLayout(form)

        self.status = QLabel('')
        self.status.setWordWrap(True)
        lay.addWidget(self.status)

        self.buttons = QDialogButtonBox(
            QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.buttons.button(QDialogButtonBox.Ok).setText('Analyse')
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        lay.addWidget(self.buttons)
        self._changed()

    # ---- file ----
    def _browse(self):
        fn, _ = QFileDialog.getOpenFileName(
            self, 'Select a spectra file', self.path.text() or self._start,
            'Spectra (*.mat *.npz);;All files (*)')
        if fn:
            self.path.setText(fn)
            self._load()

    def _load(self):
        fn = self.path.text().strip()
        if not fn or fn == getattr(self, '_loaded', None):
            return
        try:
            self.arrays, self.texts = self.sf.load_arrays(fn)
        except Exception as exc:
            self.arrays, self.texts = {}, {}
            self.info.setText(f'Could not read this file — {exc}')
            self._fill({})
            return
        self._loaded = fn
        self.info.setText(
            f'{len(self.arrays)} numeric variables, {len(self.texts)} text '
            f'variables. The roles below are a first guess from names and '
            f'shapes — check them.')
        if not self.label.text().strip():
            self.label.setText(Path(fn).stem)
        self._fill(self.sf.guess_roles(self.arrays, self.texts))

    def _fill(self, roles):
        F = None
        if roles.get('freq'):
            F = int(np.asarray(self.arrays[roles['freq']]).size)
        for role, combo in self.combos.items():
            combo.blockSignals(True)
            combo.clear()
            combo.addItem(self.NONE, None)
            for k in self.sf.candidates(self.arrays, role, F, self.texts):
                shape = (self.sf.describe(self.arrays[k])
                         if k in self.arrays else 'text')
                combo.addItem(f'{k}    ({shape})', k)
            want = roles.get(role)
            i = combo.findData(want) if want else 0
            combo.setCurrentIndex(max(i, 0))
            combo.blockSignals(False)
        self._changed()

    # ---- state ----
    def roles(self):
        return {r: c.currentData() for r, c in self.combos.items()}

    def _changed(self, *_):
        # the other lists depend on the number of frequency lines
        roles = self.roles()
        f = roles.get('freq')
        F = int(np.asarray(self.arrays[f]).size) if f else None
        if F != getattr(self, '_F', None) and self.arrays:
            self._F = F
            self._fill(roles)
            return
        problem = (self.sf.check_roles(roles) if self.arrays
                   else 'Choose a file.')
        self.status.setText(problem or 'Ready.')
        self.status.setStyleSheet('color: #a33;' if problem else
                                  'color: #2a7;')
        self.buttons.button(QDialogButtonBox.Ok).setEnabled(not problem)

    def run(self):
        """The analysis for the current choices (raises ValueError)."""
        return self.sf.analyze_file(
            self.arrays, self.roles(), self.texts,
            n_avg=self.n_avg.value(),
            label=self.label.text().strip())


# =============================================================================
# Parameter panel
# =============================================================================

class ParamPanel(QScrollArea):

    data_chosen       = Signal(str)   # a record was picked from a dialog
    window_changed    = Signal()      # t_start / t_end edited by hand
    suggest_requested = Signal()      # 'Suggest' pressed
    roles_changed     = Signal()      # a channel's role was changed by hand

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWidgetResizable(True)
        inner = QWidget()
        self.setWidget(inner)
        root = QVBoxLayout(inner)
        self.w = {}

        # ---------- record ----------
        self._info = None          # sniff of the selected file
        self._pair_info = None     # sniff of its in/out sibling, if any

        g = QGroupBox('Record')
        f = QFormLayout(g)
        self.w['data_file'] = QLineEdit()
        self.w['data_file'].setPlaceholderText('select a record …')
        browse = QPushButton('Browse …')
        browse.clicked.connect(self._pick_data)
        row = QHBoxLayout()
        row.addWidget(self.w['data_file'])
        row.addWidget(browse)
        rw = QWidget()
        rw.setLayout(row)
        f.addRow('File', rw)

        # Only used for the '<base>in.dat' / '<base>out.dat' records, where
        # the excitation and the responses are in separate files. Filled in
        # automatically when the sibling is found on disk.
        self.w['pair_file'] = QLineEdit()
        self.w['pair_file'].setPlaceholderText('(all channels in one file)')
        pair_btn = QPushButton('…')
        pair_btn.setFixedWidth(30)
        pair_btn.clicked.connect(self._pick_pair)
        rowp = QHBoxLayout()
        rowp.addWidget(self.w['pair_file'])
        rowp.addWidget(pair_btn)
        rwp = QWidget()
        rwp.setLayout(rowp)
        f.addRow('Paired with', rwp)

        self.lbl_record = QLabel('— no record selected —')
        self.lbl_record.setWordWrap(True)
        self.lbl_record.setStyleSheet('color: #666;')
        f.addRow('Layout', self.lbl_record)

        self.tbl = QTableWidget(0, 4)
        self.tbl.setHorizontalHeaderLabels(['From', 'Channel', 'Units', 'Role'])
        self.tbl.verticalHeader().setVisible(False)
        self.tbl.setMinimumHeight(150)
        hh = self.tbl.horizontalHeader()
        hh.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        hh.setSectionResizeMode(1, QHeaderView.Stretch)
        hh.setSectionResizeMode(2, QHeaderView.ResizeToContents)
        hh.setSectionResizeMode(3, QHeaderView.ResizeToContents)
        f.addRow(self.tbl)

        f.addRow('fs (0 = from time col)', self._text('fs', '0'))
        f.addRow('decimate (1 = none)', self._spin('decimate', 1, 1, 200))
        root.addWidget(g)

        # ---------- analysis window ----------
        g = QGroupBox('Analysis window')
        f = QFormLayout(g)
        self.w['signal_type'] = QComboBox()
        self.w['signal_type'].addItems(['Auto', 'Transient', 'Random'])
        f.addRow('signal type', self.w['signal_type'])
        f.addRow('t start (s)', self._text('t_start', ''))
        f.addRow('t end (s)', self._text('t_end', ''))

        btn_full = QPushButton('Full record')
        btn_full.clicked.connect(self.window_full)
        btn_sugg = QPushButton('Suggest')
        btn_sugg.setToolTip('A window to suit the detected signal type — for '
                            'a transient, the impact and its ringdown')
        btn_sugg.clicked.connect(self.suggest_requested.emit)
        roww = QHBoxLayout()
        roww.addWidget(btn_full)
        roww.addWidget(btn_sugg)
        rww = QWidget()
        rww.setLayout(roww)
        f.addRow('', rww)

        self.lbl_cost = QLabel('—')
        self.lbl_cost.setWordWrap(True)
        f.addRow('Sweep size', self.lbl_cost)
        root.addWidget(g)

        for key in ('t_start', 't_end'):
            self.w[key].editingFinished.connect(self.window_changed.emit)
        self.w['fs'].editingFinished.connect(self._refresh_cost)
        self.w['decimate'].valueChanged.connect(self._refresh_cost)
        root.addWidget(self._output_group())

        # ---------- CVA ----------
        g = QGroupBox('CVA')
        f = QFormLayout(g)
        f.addRow('lags', self._spin('lags', 50, 2, 512))
        f.addRow('tol', self._text('tol', '1e-2'))
        f.addRow('neighbors', self._spin('neighbors', 1000, 10, 100000))
        f.addRow('ranklock (0=auto)', self._spin('ranklock', 0, 0, 512))
        f.addRow('eval stride', self._spin('eval_stride', 1, 1, 10000))
        self.w['neighbor_mode'] = QComboBox()
        self.w['neighbor_mode'].addItems(['shape', 'time', 'level'])
        self.w['neighbor_mode'].setToolTip(
            'Which windows each local model is fitted from:\n'
            'shape - those whose response history looks most like the '
            'current one\n'
            'time  - those nearest in time\n'
            'level - those at the nearest response level')
        f.addRow('neighbours by', self.w['neighbor_mode'])
        self.w['use_input'] = QCheckBox('input history in each fit')
        self.w['use_input'].setChecked(True)
        self.w['use_input'].setToolTip(
            'Fit each local model with the input over its window. '
            'Unchecked gives the original output-only fit.')
        f.addRow('', self.w['use_input'])
        f.addRow('n_jobs (-1=all)', self._spin('n_jobs', 1, -1, 64))
        f.addRow('freq min (Hz)', self._text('freq_min', '0'))
        f.addRow('freq max (0=Nyq)', self._text('freq_max', '0'))
        f.addRow('sig threshold frac', self._text('sig_threshold_fraction', '0.25'))
        f.addRow('sig peak min dist', self._spin('sig_peak_mindist', 3, 1, 50))
        root.addWidget(g)

        # ---------- clustering ----------
        g = QGroupBox('Clustering')
        f = QFormLayout(g)
        f.addRow('k max', self._spin('k_max', 8, 2, 32))
        f.addRow('PCA variance %', self._text('n_pca_var', '95.0'))
        f.addRow('k-means repeats', self._spin('kmeans_rep', 20, 1, 500))
        f.addRow('n clusters (0=auto)', self._spin('n_clusters', 0, 0, 32))
        f.addRow('band f_min (Hz)', self._text('f_min', '20'))
        f.addRow('band f_max (Hz)', self._text('f_max', '400'))
        root.addWidget(g)

        # ---------- mode shapes ----------
        g = QGroupBox('Mode shapes')
        f = QFormLayout(g)
        f.addRow('min imag fraction', self._text('min_im_frac', '0.15'))
        f.addRow('zeta max', self._text('zeta_max', '0.5'))
        f.addRow('max modes plotted', self._spin('n_modes_max', 12, 1, 64))
        root.addWidget(g)

        # ---------- stages ----------
        g = QGroupBox('Stages')
        f = QVBoxLayout(g)
        for key, label, default in (
                ('run_cva',     'Stage 1 — run CVA (else load HDF5)', True),
                ('run_cluster', 'Stage 2 — cluster Phi',              True),
                ('run_modes',   'Stage 3 — extract mode shapes',      True),
                ('save_hdf5',   'Save results to HDF5',               True)):
            cb = QCheckBox(label)
            cb.setChecked(default)
            self.w[key] = cb
            f.addWidget(cb)
        root.addWidget(g)

        # ---------- nonlinearity analysis ----------
        g = QGroupBox('Nonlinearity analysis')
        g.setToolTip(
            'Needs only a loaded record with an excitation channel, not the '
            'CVA sweep. Uses the analysis window above. Run it with the '
            'Analyse Nonlinearity button.')
        f = QVBoxLayout(g)
        for key, label in (
                ('nl_spectra',  'Coherent / non-coherent / out-of-band'),
                ('nl_residual', 'Non-coherent response in time'),
                ('nl_level',    'In-band modes against level'),
                ('nl_bands',    'Peaks above the excitation band'),
                ('nl_coupling', 'Frequency coupling (source type)'),
                ('nl_regimes',  'One state or two')):
            cb = QCheckBox(label)
            cb.setChecked(True)
            self.w[key] = cb
            f.addWidget(cb)
        nf = QFormLayout()
        nf.addRow('coherence nperseg (0=auto)',
                  self._spin('nl_nperseg', 0, 0, 1 << 20))
        nf.addRow('coupling nperseg', self._spin('nl_hos_nperseg', 1024, 64,
                                                 1 << 16))
        nf.addRow('mode-track lags', self._spin('nl_lags', 2, 1, 64))
        nf.addRow('block length (s)', self._text('nl_block', '0.5'))
        holder = QWidget()
        holder.setLayout(nf)
        f.addWidget(holder)
        root.addWidget(g)

        # ---------- plots ----------
        g = QGroupBox('Plots')
        f = QVBoxLayout(g)
        for key, label in (
                ('plot_time_history',   'Time history (drag to set the window)'),
                ('plot_psd',            'Spectral density (excitation + response)'),
                ('plot_significance',   'Eigenvalue significance'),
                ('plot_freq_deviation', 'Frequency deviation'),
                ('plot_reconstruction', 'Modal reconstruction'),
                ('plot_iterated',       'Iterated prediction'),
                ('plot_clusters',       'Cluster diagnostics (8)'),
                ('plot_modes',          'Mode shapes (3+)')):
            cb = QCheckBox(label)
            cb.setChecked(True)
            self.w[key] = cb
            f.addWidget(cb)

        pf = QFormLayout()
        pf.addRow('history input ch', self._spin('th_in_ch', 0, 0, 256))
        pf.addRow('history responses', self._spin('th_max_out', 3, 1, 32))
        pf.addRow('PSD nperseg (0=auto)', self._spin('psd_nperseg', 0, 0, 65536))
        pf.addRow('PSD f max (0=Nyq)', self._text('psd_fmax', '0'))
        pf.addRow('z threshold', self._text('z_threshold', '0.98'))
        pf.addRow('band half (Hz)', self._text('band_half', '20.0'))
        pf.addRow('MA window', self._spin('ma_window', 20, 1, 1000))
        pf.addRow('channel', self._spin('channel', 0, 0, 256))
        pf.addRow('iter horizon K', self._spin('iter_K', 20, 1, 2000))
        pf.addRow('iter stride', self._spin('iter_stride', 100, 1, 100000))
        pf.addRow('figure DPI', self._spin('dpi', 150, 50, 600))
        holder = QWidget()
        holder.setLayout(pf)
        f.addWidget(holder)
        root.addWidget(g)

        # Wired here rather than at creation: the CVA group, which owns
        # lags and the stride, is built after the record group.
        for key in ('lags', 'eval_stride', 'neighbors'):
            self.w[key].valueChanged.connect(self._refresh_cost)

        root.addStretch(1)

    # ---------- widget helpers ----------
    def _spin(self, key, default, lo, hi):
        sb = QSpinBox()
        sb.setRange(lo, hi)
        sb.setValue(default)
        self.w[key] = sb
        return sb

    def _text(self, key, default):
        le = QLineEdit(default)
        le.setMaximumWidth(120)
        self.w[key] = le
        return le

    def _pick_data(self):
        start = self.w['data_file'].text() or str(Path.home())
        fn, _ = QFileDialog.getOpenFileName(
            self, 'Select data record', start,
            'Records (*.txt *.dat *.csv *.mat *.uff *.unv);;All files (*)')
        if fn:
            self.w['data_file'].setText(fn)
            self.w['pair_file'].setText('')
            self._sniff(fn)
            self.data_chosen.emit(fn)

    def _pick_results(self):
        d = QFileDialog.getExistingDirectory(
            self, 'Results root', self.w['results_root'].text())
        if d:
            self.w['results_root'].setText(d)

    def _output_group(self):
        g = QGroupBox('Output')
        f = QFormLayout(g)
        self.w['results_root'] = QLineEdit(str(DEFAULT_RESULTS_ROOT))
        pick_out = QPushButton('…')
        pick_out.setFixedWidth(30)
        pick_out.clicked.connect(self._pick_results)
        row = QHBoxLayout()
        row.addWidget(self.w['results_root'])
        row.addWidget(pick_out)
        rw = QWidget()
        rw.setLayout(row)
        f.addRow('Results root', rw)
        return g

    def _pick_pair(self):
        start = self.w['data_file'].text() or str(Path.home())
        fn, _ = QFileDialog.getOpenFileName(
            self, 'Select the matching response file', start,
            'Data (*.txt *.dat *.csv *.mat *.uff *.unv);;All files (*)')
        if fn:
            self.w['pair_file'].setText(fn)
            self._sniff(self.w['data_file'].text(), keep_pair=True)

    # ---------- record inspection ----------
    def _role_infos(self):
        """(excitation file, response file) — the second is None when one
        file holds every channel."""
        if self._info is None:
            return None, None
        if self._pair_info is None:
            return self._info, None
        if self._info.kind == 'response':
            return self._pair_info, self._info
        return self._info, self._pair_info

    def _sniff(self, path, keep_pair=False):
        """Describe the chosen record and fill the channel table from it."""
        try:
            self._info = sniff_record(path)
        except Exception as exc:
            self._info = self._pair_info = None
            self.tbl.setRowCount(0)
            self.lbl_record.setText(f'Could not read this file — {exc}')
            self.lbl_cost.setText('—')
            return

        pair = None
        if keep_pair and self.w['pair_file'].text().strip():
            pair = Path(self.w['pair_file'].text().strip())
        elif self._info.pair is not None:
            pair = self._info.pair
        self._pair_info = None
        if pair is not None and Path(pair) != Path(self._info.path):
            try:
                self._pair_info = sniff_record(pair)
            except Exception:
                self._pair_info = None
        self.w['pair_file'].setText(
            str(self._pair_info.path) if self._pair_info else '')

        spec = default_spec(self._info, pair_info=self._pair_info)
        self._fill_table(spec)

        # A record that carries its own time column sets the rate; the fs
        # field stays at 0 so the time column is believed rather than
        # overridden by whatever was left in the box.
        if self._info.time_col is not None:
            self.w['fs'].setText('0')
        elif self._info.fs:
            # the rate is in the file's header (UFF)
            self.w['fs'].setText(f'{self._info.fs:.6g}')
        elif not self._num_or_none('fs'):
            self.w['fs'].setText('')

        in_info, out_info = self._role_infos()
        txt = in_info.describe()
        if out_info is not None:
            txt += f'\nresponses: {out_info.path.name} — {out_info.describe()}'
        if in_info.time_col is None and not in_info.fs:
            txt += '\nNo time column — enter a sample rate below.'
        self.lbl_record.setText(txt)
        self.window_full()

    def _fill_table(self, spec):
        in_info, out_info = self._role_infos()
        rows = []
        if out_info is None:
            for c in range(in_info.n_col):
                role = ('Time' if c == spec.time_col else
                        'Excitation' if c in spec.in_cols else
                        'Response' if c in spec.out_cols else 'Ignore')
                rows.append(('', c, in_info, role))
        else:
            for c in range(in_info.n_col):
                rows.append(('in', c, in_info,
                             'Excitation' if c in spec.in_cols else 'Ignore'))
            for c in range(out_info.n_col):
                rows.append(('out', c, out_info,
                             'Response' if c in spec.out_cols else 'Ignore'))

        self.tbl.setRowCount(len(rows))
        for r, (src, c, info, role) in enumerate(rows):
            for col, text in ((0, src or '—'),
                              (1, info.channel_names()[c]),
                              (2, info.channel_units()[c])):
                item = QTableWidgetItem(text)
                item.setFlags(item.flags() & ~Qt.ItemIsEditable)
                self.tbl.setItem(r, col, item)
            combo = QComboBox()
            combo.addItems(ROLES)
            combo.setCurrentText(role)
            combo.setProperty('src', src)
            combo.setProperty('col', c)
            combo.currentTextChanged.connect(self._refresh_cost)
            combo.currentTextChanged.connect(
                lambda *_: self.roles_changed.emit())
            self.tbl.setCellWidget(r, 3, combo)
        self._refresh_cost()

    # ---------- window ----------
    def _num_or_none(self, key):
        raw = self.w[key].text().strip()
        if raw == '':
            return None
        try:
            v = float(raw)
        except ValueError:
            return None
        return v or None

    def needs_fs(self):
        """True when the record cannot be read until a rate is entered."""
        if self._info is None:
            return False
        in_info, _ = self._role_infos()
        if in_info is None or in_info.time_col is not None:
            return False
        return not self._num_or_none('fs')

    def window_full(self):
        self.w['t_start'].setText('')
        self.w['t_end'].setText('')
        self._refresh_cost()
        self.window_changed.emit()

    def set_window(self, t0, t1):
        self.w['t_start'].setText(f'{t0:.5f}')
        self.w['t_end'].setText(f'{t1:.5f}')
        self._refresh_cost()
        self.window_changed.emit()

    def _effective_fs(self):
        fs = self._num_or_none('fs')
        if fs:
            return fs
        in_info, _ = self._role_infos()
        return in_info.fs if in_info else None

    def _refresh_cost(self, *_):
        """How big a sweep the current record, decimation and window imply."""
        if self._info is None or 'lags' not in self.w:
            return
        in_info, out_info = self._role_infos()
        base = out_info or in_info
        dec = max(1, self.w['decimate'].value())
        fs = self._effective_fs()
        fs_eff = fs / dec if fs else None
        n = max(0, base.n_samp // dec)

        n_sel = n
        if fs_eff:
            t0 = in_info.t0 if in_info.time_col is not None else 0.0
            lo = self._num_or_none('t_start')
            hi = self._num_or_none('t_end')
            lo = t0 if lo is None else lo
            hi = (t0 + n / fs_eff) if hi is None else hi
            n_sel = min(n, max(0, int(round((hi - lo) * fs_eff))))

        lags = self.w['lags'].value()
        stride = max(1, self.w['eval_stride'].value())
        n_win = max(0, -(-(n_sel - lags) // stride)) if n_sel > lags else 0

        txt = f'{n_sel} samples'
        if fs_eff:
            txt += f'  ({n_sel / fs_eff:.3f} s at {fs_eff:.1f} Hz)'
        txt += f'  ->  {n_win} CVA windows'
        if n_sel <= self.w['neighbors'].value() + lags:
            txt += (f'\n⚠ too short — the sweep needs more than '
                    f'neighbors + lags = {self.w["neighbors"].value() + lags} '
                    f'samples')
        elif n_win > 20000:
            txt += '\n⚠ a sweep this long runs for hours — decimate, ' \
                   'shorten the window, or raise the eval stride'
        self.lbl_cost.setText(txt)

    # ---------- spec ----------
    def record_spec(self) -> RecordSpec:
        """Turn the panel's state into a RecordSpec for cva_record."""
        path = Path(self.w['data_file'].text().strip())
        if self._info is None or Path(self._info.path) != path:
            self._sniff(str(path), keep_pair=True)
        if self._info is None:
            raise ValueError(f'Could not read {path.name}.')

        in_info, out_info = self._role_infos()
        time_col, in_cols, out_cols = None, [], []
        for r in range(self.tbl.rowCount()):
            combo = self.tbl.cellWidget(r, 3)
            src, col = combo.property('src'), int(combo.property('col'))
            role = combo.currentText()
            if role == 'Time':
                if src == 'out':
                    raise ValueError(
                        'The time column must come from the excitation file.')
                time_col = col
            elif role == 'Excitation':
                if src == 'out':
                    raise ValueError(
                        f'{out_info.path.name} holds the responses, so its '
                        f'columns cannot be the excitation. Swap the two '
                        f'files if they are the wrong way round.')
                in_cols.append(col)
            elif role == 'Response':
                if out_info is not None and src != 'out':
                    raise ValueError(
                        f'{in_info.path.name} holds the excitation, so its '
                        f'columns cannot be responses.')
                out_cols.append(col)

        # no excitation column is allowed: a record of responses only, for
        # which the loader assumes an impulse just before the response
        if not out_cols:
            raise ValueError('No channel is marked as a response.')
        if time_col is None and not self._num_or_none('fs'):
            raise ValueError(
                f'{Path(in_info.path).name} has no time column, so it needs a '
                f'sample rate — type one into the fs box and press Enter.')

        return RecordSpec(
            input_path=Path(in_info.path),
            response_path=Path(out_info.path) if out_info else None,
            time_col=time_col,
            in_cols=in_cols, out_cols=out_cols,
            fs=self._num_or_none('fs'),
            decimate=max(1, self.w['decimate'].value()),
            t_start=self._num_or_none('t_start'),
            t_end=self._num_or_none('t_end'))

    # ---------- collect ----------
    def values(self):
        def num(key, cast=float):
            raw = self.w[key].text().strip()
            if raw == '':
                return cast(0)
            return cast(raw)

        p = {}
        for key, widget in self.w.items():
            if isinstance(widget, QSpinBox):
                p[key] = widget.value()
            elif isinstance(widget, QCheckBox):
                p[key] = widget.isChecked()
            elif isinstance(widget, QComboBox):
                p[key] = widget.currentText()
            else:
                p[key] = widget.text().strip()

        for key in ('tol', 'fs', 'freq_min', 'freq_max',
                    'sig_threshold_fraction', 'n_pca_var', 'f_min', 'f_max',
                    'min_im_frac', 'zeta_max', 'z_threshold', 'band_half',
                    'psd_fmax', 'nl_block'):
            p[key] = num(key)

        p['fs'] = p['fs'] or None
        if not p['data_file']:
            raise ValueError('No data file selected.')
        if not Path(p['data_file']).exists():
            raise ValueError(f'Data file not found:\n{p["data_file"]}')

        p['t_start'] = self._num_or_none('t_start')
        p['t_end'] = self._num_or_none('t_end')
        p['spec'] = self.record_spec()

        stem = Path(p['data_file']).stem
        run_dir = Path(p['results_root']) / stem
        p['stem'] = stem
        p['run_dir'] = run_dir
        p['fig_dir'] = run_dir / 'figures'
        p['h5_run'] = run_dir / f'{stem}_cva.h5'
        p['h5_clust'] = run_dir / f'{stem}_clusters.h5'
        p['h5_modes'] = run_dir / f'{stem}_modes.h5'
        return p


# =============================================================================
# Main window
# =============================================================================

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle('CVApy — Local Canonical Variate Analysis')
        self.resize(1500, 950)

        self.run_obj = None
        self._nl_res = None          # results of the nonlinearity analyses
        self.clust_obj = None
        self.ms_obj = None
        self.nn_run = None           # the network fit, as a run
        self.nn_clust = None
        self.nn_ms = None
        self.nn_slow = None          # (run, clust, ms) of a pair's slow model
        self.thread = None
        self.worker = None
        self._figs = []
        self._fail_title = 'Pipeline failed'   # retitled per operation
        self._cache = {}          # {path string: parsed array}
        self._stamps = {}         # {path string: (mtime, size)} for the above
        self._spans = []          # drag-to-select handles on the time history

        self.params = ParamPanel()
        self.params.setMinimumWidth(330)
        self.params.setMaximumWidth(430)
        self.params.data_chosen.connect(self._on_data_chosen)
        self.params.roles_changed.connect(self._on_roles_changed)
        self.params.suggest_requested.connect(self.on_suggest)
        # Typing a rate is the one thing standing between a no-time-column
        # record and being read, so Enter there just loads it.
        self.params.w['fs'].returnPressed.connect(self.load_preview)
        self.params.window_changed.connect(self.refresh_window_view)

        self.btn_preview = QPushButton('Load record')
        self.btn_preview.setToolTip(
            'Read the whole record and plot its time history and spectral '
            'density, so the analysis window can be chosen from them')
        self.btn_preview.clicked.connect(self.load_preview)
        self.btn_run = QPushButton('Run Pipeline')
        self.btn_run.setDefault(True)
        self.btn_run.clicked.connect(self.start_pipeline)
        self.btn_nl = QPushButton('Analyse Nonlinearity')
        self.btn_nl.setToolTip(
            'Run the ticked nonlinearity analyses on the loaded record, '
            'over the analysis window. Independent of the CVA pipeline.')
        self.btn_nl.setEnabled(False)
        self.btn_nl.clicked.connect(self.start_nonlinear)
        self.btn_stop = QPushButton('Stop')
        self.btn_stop.setEnabled(False)
        self.btn_stop.clicked.connect(self.stop_pipeline)
        self.btn_plots = QPushButton('Regenerate Plots')
        self.btn_plots.setEnabled(False)
        self.btn_plots.clicked.connect(self.build_figures)
        self.btn_spectra = QPushButton('Analyse Spectra File …')
        self.btn_spectra.setToolTip(
            'For a test where only spectra were kept: the coherent / '
            'non-coherent / out-of-band split from stored frequency '
            'responses, cross-spectra and coherence (.mat or .npz). '
            'Independent of the record above.')
        self.btn_spectra.clicked.connect(self.analyse_spectra_file)
        self.btn_nn = QPushButton('Fit Network …')
        self.btn_nn.setToolTip(
            'Fit a neural network to the loaded record, tuned over a '
            'short run of its own predictions, and repeat the pipeline '
            'plots for it in tabs marked NN. Needs PyTorch.')
        self.btn_nn.setEnabled(False)
        self.btn_nn.clicked.connect(self.start_network)
        self.btn_lad = QPushButton('Ladder of Models …')
        self.btn_lad.setToolTip(
            'Fit the loaded record at the full sample rate and at each '
            'halving of it, and show the poles the runs agree on, along '
            'time, on a page named Ladder. A second page shows each '
            'mode\'s frequency against its amplitude and the coupling '
            'between fast and slow modes.')
        self.btn_lad.setEnabled(False)
        self.btn_lad.clicked.connect(self.start_ladder)
        self._sp_res = None
        self._lad = None             # the last ladder: lad, con, trk, ...

        btns = QGridLayout()
        btns.addWidget(self.btn_preview, 0, 0)
        btns.addWidget(self.btn_plots, 0, 1)
        btns.addWidget(self.btn_run, 1, 0)
        btns.addWidget(self.btn_nl, 1, 1)
        btns.addWidget(self.btn_nn, 2, 0)
        btns.addWidget(self.btn_spectra, 2, 1)
        btns.addWidget(self.btn_lad, 3, 0)
        btns.addWidget(self.btn_stop, 3, 1)

        left = QWidget()
        ll = QVBoxLayout(left)
        ll.setContentsMargins(4, 4, 4, 4)
        ll.addWidget(self.params)
        ll.addLayout(btns)

        self.tabs = QTabWidget()
        self.tabs.setTabsClosable(False)
        self.tabs.setDocumentMode(True)
        placeholder = QLabel(
            'Select a record — its time history and spectral density appear '
            'here.\n\nDrag across the time history to set the analysis '
            'window, or press Suggest.\nThen press Run Pipeline.')
        placeholder.setAlignment(Qt.AlignCenter)
        self.tabs.addTab(placeholder, 'Figures')

        self.logpane = QPlainTextEdit()
        self.logpane.setReadOnly(True)
        self.logpane.setMaximumBlockCount(5000)
        self.logpane.setFont(QFont('Menlo', 11))

        right = QSplitter(Qt.Vertical)
        right.addWidget(self.tabs)
        right.addWidget(self.logpane)
        right.setSizes([680, 240])

        split = QSplitter(Qt.Horizontal)
        split.addWidget(left)
        split.addWidget(right)
        split.setSizes([370, 1130])
        self.setCentralWidget(split)

        # Workers hand their output over through plain buffers; this timer
        # is what moves it onto the screen (see _LineBuffer).
        self._poll = QTimer(self)
        self._poll.setInterval(100)
        self._poll.timeout.connect(self._drain_worker)
        self._last_status = None

        self.progress = QProgressBar()
        self.progress.setMaximumWidth(300)
        self.progress.setMinimumWidth(240)
        self.progress.setTextVisible(True)
        self.progress.setFormat('%p%')
        self.progress.setValue(0)
        self.statusBar().addPermanentWidget(self.progress)
        self.statusBar().showMessage('Ready')

        self._build_menus()

    # ------------------------------------------------------------------
    def _build_menus(self):
        m = self.menuBar().addMenu('&File')
        a = QAction('Open Data Record …', self)
        a.triggered.connect(self.params._pick_data)
        m.addAction(a)
        a = QAction('Save All Figures', self)
        a.triggered.connect(self.save_figures)
        m.addAction(a)
        m.addSeparator()
        a = QAction('Quit', self)
        a.triggered.connect(self.close)
        m.addAction(a)

        m = self.menuBar().addMenu('&Run')
        a = QAction('Load Record + Plots', self)
        a.triggered.connect(self.load_preview)
        m.addAction(a)
        a = QAction('Run Pipeline', self)
        a.triggered.connect(self.start_pipeline)
        m.addAction(a)
        a = QAction('Regenerate Plots', self)
        a.triggered.connect(self.build_figures)
        m.addAction(a)
        a = QAction('Ladder of Models …', self)
        a.triggered.connect(self.start_ladder)
        m.addAction(a)

    # ------------------------------------------------------------------
    @Slot(str)
    def append_log(self, line):
        self.logpane.appendPlainText(line)

    @Slot(int, str)
    def set_progress(self, pct, label):
        self.progress.setValue(max(0, min(100, pct)))
        self.statusBar().showMessage(label)

    # ------------------------------------------------------------------
    def _drain_worker(self):
        """Move whatever the worker has produced into the log and the bar."""
        w = self.worker
        if w is None:
            return
        lines = getattr(w, 'lines', None)
        if lines:
            while True:
                try:
                    self.append_log(lines.popleft())
                except IndexError:
                    break
        status = getattr(w, 'status', None)
        if status is not None and status != self._last_status:
            self._last_status = status
            self.set_progress(*status)

    # ------------------------------------------------------------------
    def _busy(self, busy, label=''):
        """Indeterminate bar for work with no measurable progress."""
        if busy:
            self.progress.setRange(0, 0)
            self.statusBar().showMessage(label)
        else:
            self.progress.setRange(0, 100)

    # ------------------------------------------------------------------
    @Slot(str)
    def _on_roles_changed(self):
        """The record in memory was read with the old roles. The analyses
        work on that record, so they wait until it is read again."""
        if self.run_obj is None:
            return
        self.btn_nn.setEnabled(False)
        self.btn_lad.setEnabled(False)
        self.btn_nl.setEnabled(False)
        self.btn_plots.setEnabled(False)
        self.statusBar().showMessage(
            'Channel roles changed — press "Load record" to read the record '
            'with the new roles.')

    def _on_data_chosen(self, path):
        """
        Load the record the moment it is picked — unless it cannot be read
        yet.

        A record with no time column needs a sample rate, and firing the
        load anyway threw a modal failure dialog over the very panel the
        rate has to be typed into.
        """
        if self.params.needs_fs():
            msg = (f'{Path(path).name} has no time column — type a sample '
                   f'rate into fs and press Enter.')
            self.statusBar().showMessage(msg)
            self.append_log(f'--- {msg} ---')
            self.params.w['fs'].setFocus()
            self.params.w['fs'].selectAll()
            return
        self.load_preview()

    def load_preview(self, *_):
        """Parse the selected record and plot its spectral densities."""
        if self.thread is not None:
            return
        try:
            p = self.params.values()
        except ValueError as e:
            QMessageBox.warning(self, 'Check parameters', str(e))
            return

        self._fail_title = 'Could not read the record'
        self.logpane.clear()
        self.append_log(f'--- Loading {Path(p["data_file"]).name} ---')
        self.btn_run.setEnabled(False)
        self.btn_preview.setEnabled(False)
        self.btn_plots.setEnabled(False)
        self._busy(True, 'Reading record …')

        self.thread = QThread(self)
        self.worker = PreviewWorker(p, cache=self._cached_arrays())
        self.worker.moveToThread(self.thread)
        self.thread.started.connect(self.worker.execute)
        self.worker.done.connect(self.on_preview_done)
        self.worker.failed.connect(self.on_failed)
        self._last_status = None
        self._poll.start()
        self.thread.start()

    @Slot(object, object)
    def on_preview_done(self, run, cache):
        self._busy(False)
        self._teardown_thread()
        self._remember(cache)
        # A new record invalidates anything held from the previous one.
        self.run_obj, self.clust_obj, self.ms_obj = run, None, None
        self._nl_res = None
        self.nn_run = self.nn_clust = self.nn_ms = self.nn_slow = None
        self._lad = None
        self.btn_plots.setEnabled(True)
        self.btn_nl.setEnabled(run.inputd is not None)
        self.btn_nn.setEnabled(run.inputd is not None)
        self.btn_lad.setEnabled(run.inputd is not None)
        self.progress.setValue(0)
        self.build_figures()
        # after build_figures, which writes its own status line
        self.statusBar().showMessage(
            f'{run.data_file.name} — {run.n_in} input'
            f'{"s" if run.n_in > 1 else ""}, {run.n_out} responses, '
            f'fs={run.fs:.1f} Hz, {len(run.time)} samples')

    @staticmethod
    def _stamp(path):
        try:
            st = Path(path).stat()
            return (st.st_mtime_ns, st.st_size)
        except OSError:
            return (0, 0)

    def _remember(self, cache):
        """Keep the arrays the preview read, with a stamp of each file."""
        self._cache = dict(cache or {})
        self._stamps = {k: self._stamp(k) for k in self._cache}

    def _cached_arrays(self):
        """The remembered arrays, minus any whose file changed on disk."""
        return {k: v for k, v in self._cache.items()
                if self._stamps.get(k) == self._stamp(k)}

    # ------------------------------------------------------------------
    def start_pipeline(self):
        if self.thread is not None:
            return
        try:
            p = self.params.values()
        except ValueError as e:
            QMessageBox.warning(self, 'Check parameters', str(e))
            return

        self._fail_title = 'Pipeline failed'
        p['run_dir'].mkdir(parents=True, exist_ok=True)
        p['fig_dir'].mkdir(parents=True, exist_ok=True)

        self.logpane.clear()
        self.append_log('=' * 62)
        self.append_log(f'  CVA Pipeline — {p["stem"]}')
        self.append_log(f'  data    : {p["data_file"]}')
        self.append_log(f'  results : {p["run_dir"]}')
        self.append_log(f'  lags={p["lags"]}  tol={p["tol"]:.0e}  '
                        f'neighbors={p["neighbors"]}  n_jobs={p["n_jobs"]}')
        self.append_log('=' * 62)

        self.btn_run.setEnabled(False)
        self.btn_preview.setEnabled(False)
        self.btn_plots.setEnabled(False)
        self.btn_nn.setEnabled(False)
        self.btn_lad.setEnabled(False)
        self.btn_stop.setEnabled(True)
        self.progress.setValue(0)

        # A preview-only run holds data but no windows — nothing to reuse.
        existing = (self.run_obj, self.clust_obj, self.ms_obj)
        if self.run_obj is not None and not self.run_obj.windows:
            existing = (None, None, None)

        self.thread = QThread(self)
        self.worker = PipelineWorker(
            p, existing=existing, cache=self._cached_arrays())
        self.worker.moveToThread(self.thread)
        self.thread.started.connect(self.worker.execute)
        self.worker.done.connect(self.on_done)
        self.worker.failed.connect(self.on_failed)
        self._last_status = None
        self._poll.start()
        self.thread.start()

    def stop_pipeline(self):
        if self.worker is not None:
            self.worker.request_stop()
            self.btn_stop.setEnabled(False)
            self.statusBar().showMessage(
                'Stopping — at the next window, or the end of the current '
                'analysis step …')

    def _teardown_thread(self):
        self._drain_worker()          # whatever arrived since the last tick
        self._poll.stop()
        if self.thread is not None:
            self.thread.quit()
            self.thread.wait()
            self.thread = None
            self.worker = None
        self.btn_run.setEnabled(True)
        self.btn_preview.setEnabled(True)
        self.btn_stop.setEnabled(False)
        has_in = (self.run_obj is not None
                  and self.run_obj.inputd is not None)
        self.btn_nl.setEnabled(has_in)
        self.btn_nn.setEnabled(has_in)
        self.btn_lad.setEnabled(has_in)

    @Slot(object, object, object)
    def on_done(self, run, clust, ms):
        # A stopped run hands back None — keep the record already loaded so
        # its spectra stay on screen instead of emptying the window.
        if run is not None:
            self.run_obj, self.clust_obj, self.ms_obj = run, clust, ms
        self._teardown_thread()
        self.btn_plots.setEnabled(self.run_obj is not None)
        if run is not None:
            self.append_log('\n' + repr(run))
        if clust is not None:
            self.append_log(repr(clust))
        if ms is not None:
            self.append_log(repr(ms))
        self.build_figures()

    @Slot(str)
    def on_failed(self, tb):
        self._busy(False)
        self._teardown_thread()
        self.progress.setValue(0)
        self.statusBar().showMessage('Failed')
        title = getattr(self, '_fail_title', 'Pipeline failed')
        self.append_log(f'\n*** {title.upper()} ***\n' + tb)
        QMessageBox.critical(self, title, tb.strip().splitlines()[-1])

    # ------------------------------------------------------------------
    # nonlinearity analysis (cva_report): independent of the CVA pipeline
    # ------------------------------------------------------------------
    NL_STEPS = (('nl_spectra', 'spectra'), ('nl_residual', 'residual'),
                ('nl_level', 'level'), ('nl_bands', 'bands'),
                ('nl_coupling', 'coupling'), ('nl_regimes', 'regimes'))

    def _nl_steps(self, p):
        return [step for key, step in self.NL_STEPS if p[key]]

    def start_nonlinear(self):
        """Run the ticked nonlinearity analyses on the loaded record."""
        if self.thread is not None:
            return
        run = self.run_obj
        if run is None or run.datout is None:
            QMessageBox.information(self, 'No record',
                                    'Load a record first.')
            return
        if run.inputd is None:
            QMessageBox.information(
                self, 'No excitation channel',
                'These analyses need an excitation channel. Give one '
                'column the Excitation role in the Record panel and '
                'reload.')
            return
        try:
            p = self.params.values()
        except ValueError as e:
            QMessageBox.warning(self, 'Check parameters', str(e))
            return
        steps = self._nl_steps(p)
        if not steps:
            QMessageBox.information(self, 'Nothing ticked',
                                    'Tick at least one analysis.')
            return

        t = np.asarray(run.time, float)
        lo = t[0] if p['t_start'] is None else p['t_start']
        hi = t[-1] if p['t_end'] is None else p['t_end']
        m = (t >= lo) & (t <= hi)
        if m.sum() < 2048:
            QMessageBox.warning(
                self, 'Window too short',
                f'The analysis window holds {int(m.sum())} samples; these '
                f'analyses need a few thousand at least.')
            return
        U = np.asarray(run.inputd, float)
        U = U[m] if U.ndim == 1 else U[m, :]
        Y = np.asarray(run.datout, float)[m]
        names = list(getattr(run, 'out_names', None) or [])
        if len(names) != Y.shape[1]:
            names = None

        self._fail_title = 'Nonlinearity analysis failed'
        self.append_log('\n' + '=' * 62)
        self.append_log(f'  Nonlinearity analysis — {t[m][0]:.3f} to '
                        f'{t[m][-1]:.3f} s, {int(m.sum())} samples, '
                        f'{Y.shape[1]} responses')
        self.append_log('  ' + ', '.join(steps))
        self.append_log('=' * 62)
        for b in (self.btn_run, self.btn_preview, self.btn_plots,
                  self.btn_nl, self.btn_nn, self.btn_lad):
            b.setEnabled(False)
        self.btn_stop.setEnabled(True)
        self.progress.setValue(0)

        kw = dict(label=Path(p['data_file']).stem, names=names,
                  channel=p['channel'], nperseg=p['nl_nperseg'],
                  hos_nperseg=p['nl_hos_nperseg'], track_lags=p['nl_lags'],
                  block_sec=p['nl_block'] or 0.5, steps=steps)
        self.thread = QThread(self)
        self.worker = NonlinearWorker(U, Y, float(run.fs), t[m], kw)
        self.worker.moveToThread(self.thread)
        self.thread.started.connect(self.worker.execute)
        self.worker.done.connect(self.on_nonlinear_done)
        self.worker.failed.connect(self.on_failed)
        self._last_status = None
        self._poll.start()
        self.thread.start()

    @Slot(object, str)
    def on_nonlinear_done(self, res, text):
        self._teardown_thread()
        self.btn_plots.setEnabled(self.run_obj is not None)
        self._nl_res = res
        self.append_log(text)
        self.build_figures(select='Nonlinearity')

    # ------------------------------------------------------------------
    # ------------------------------------------------------------------
    # neural network fit (cva_nn_run): the pipeline plots, from a network
    # ------------------------------------------------------------------
    NN_PREFIX = 'NN '
    NN_SLOW_PREFIX = 'NN slow '

    def start_network(self):
        """Fit the network to the loaded record over the analysis window."""
        if self.thread is not None:
            return
        run = self.run_obj
        if run is None or run.datout is None or run.inputd is None:
            QMessageBox.information(
                self, 'No record',
                'Load a record with an excitation channel first.')
            return
        import importlib.util
        if importlib.util.find_spec('torch') is None:
            QMessageBox.warning(
                self, 'PyTorch not installed',
                'The network fit needs PyTorch:\n\n    conda install -n cvapy -c conda-forge pytorch')
            return
        try:
            p = self.params.values()
        except ValueError as e:
            QMessageBox.warning(self, 'Check parameters', str(e))
            return
        t = np.asarray(run.time, float)
        lo = t[0] if p['t_start'] is None else p['t_start']
        hi = t[-1] if p['t_end'] is None else p['t_end']
        m = (t >= lo) & (t <= hi)
        if m.sum() < 1000:
            QMessageBox.warning(
                self, 'Window too short',
                f'The analysis window holds {int(m.sum())} samples; the '
                f'network needs a thousand at the very least, and several '
                f'thousand to be trusted.')
            return
        U_all = np.asarray(run.inputd, float).reshape(len(t), -1)
        kind = self.params.w['signal_type'].currentText().lower()
        if kind == 'auto':
            kind = cva_record.classify(U_all[m], run.datout[m]).kind
        measured = not (run.meta or {}).get('assumed_impulse', False)
        dlg = NetworkDialog(self, int(m.sum()), float(run.fs),
                            p['neighbors'], p['eval_stride'],
                            transient=(kind == 'transient'),
                            measured_input=measured)
        if dlg.exec() != QDialog.Accepted:
            return
        st = dlg.settings()
        skip = st.pop('skip')
        if st['response_only']:
            # a model with no input cannot follow the impact itself: start
            # after the last sample where the excitation is still acting
            a = np.abs(U_all).max(axis=1)
            acting = np.nonzero(m & (a > 0.01 * a[m].max()))[0] \
                if a[m].max() > 0 else np.array([], int)
            if acting.size:
                if not st['transient'] and acting.size > 0.01 * m.sum():
                    QMessageBox.warning(
                        self, 'The excitation acts throughout',
                        'A responses-only fit is for a free decay. This '
                        'window has excitation all along it.')
                    return
                m = m & (np.arange(len(t)) > acting[-1] + skip)
                self.append_log(
                    f'  responses only: the fit starts at {t[m][0]:.4f} s, '
                    f'after the excitation')
            if m.sum() < 1000:
                QMessageBox.warning(
                    self, 'Window too short',
                    f'Only {int(m.sum())} samples follow the excitation.')
                return
        if st['average'] >= m.sum() // 2:
            QMessageBox.warning(
                self, 'Averaging span too long',
                'Each local model would be read from more than half the '
                'window. Shorten the span.')
            return
        q = int(st['slow_decimate'])
        if q > 1 and m.sum() // q < 540:
            QMessageBox.warning(
                self, 'Second model: too few samples',
                f'Decimated by {q}, the window holds {int(m.sum()) // q} '
                f'samples; the second model needs about 550. Lower the '
                f'decimation or lengthen the window.')
            return
        U = np.asarray(run.inputd, float).reshape(len(t), -1)[m]
        Y = np.asarray(run.datout, float)[m]

        self._fail_title = 'Network fit failed'
        self.append_log('\n' + '=' * 62)
        self.append_log(f'  Network fit — {t[m][0]:.3f} to {t[m][-1]:.3f} s, '
                        f'{int(m.sum())} samples, {Y.shape[1]} responses')
        self.append_log('  ' + ', '.join(f'{k}={v:.3g}' if isinstance(v, float)
                                         else f'{k}={v}'
                                         for k, v in st.items()))
        self.append_log('=' * 62)
        for b in (self.btn_run, self.btn_preview, self.btn_plots,
                  self.btn_nl, self.btn_nn, self.btn_lad):
            b.setEnabled(False)
        self.btn_stop.setEnabled(True)
        self.progress.setValue(0)

        self.thread = QThread(self)
        self.worker = NetworkWorker(t[m], U, Y, float(run.fs), p, st, run)
        self.worker.moveToThread(self.thread)
        self.thread.started.connect(self.worker.execute)
        self.worker.done.connect(self.on_network_done)
        self.worker.failed.connect(self.on_failed)
        self._last_status = None
        self._poll.start()
        self.thread.start()

    @Slot(object, object, object, object)
    def on_network_done(self, run, clust, ms, slow):
        self._teardown_thread()
        self.btn_plots.setEnabled(self.run_obj is not None)
        if run is None:
            return
        self.nn_run, self.nn_clust, self.nn_ms = run, clust, ms
        self.nn_slow = slow
        self.append_log('\n' + run.describe())
        self.append_log(repr(clust))
        if slow is not None:
            self.append_log('\n' + slow[0].describe())
            self.append_log(repr(slow[1]))
        self.build_figures(select=self.NN_PREFIX + 'Free run')

    # ------------------------------------------------------------------
    # ladder of models (cva_ladder): the poles several runs agree on
    # ------------------------------------------------------------------
    LADDER_TAB = 'Ladder'
    AMPLITUDE_TAB = 'Ladder: amplitude'

    def start_ladder(self):
        """Fit the ladder to the loaded record over the analysis window."""
        if self.thread is not None:
            return
        run = self.run_obj
        if run is None or run.datout is None or run.inputd is None:
            QMessageBox.information(
                self, 'No record',
                'Load a record first.')
            return
        try:
            p = self.params.values()
        except ValueError as e:
            QMessageBox.warning(self, 'Check parameters', str(e))
            return
        t = np.asarray(run.time, float)
        lo = t[0] if p['t_start'] is None else p['t_start']
        hi = t[-1] if p['t_end'] is None else p['t_end']
        m = (t >= lo) & (t <= hi)
        U_all = np.asarray(run.inputd, float).reshape(len(t), -1)
        measured = not (run.meta or {}).get('assumed_impulse', False)
        # the dialog shows the rates for the window as it stands; a
        # responses-only fit starts later, so the window is settled first
        # only where there is no choice
        a = np.abs(U_all).max(axis=1)
        acting = (np.nonzero(m & (a > 0.01 * a[m].max()))[0]
                  if m.any() and a[m].max() > 0 else np.array([], int))
        after = m & (np.arange(len(t)) > (acting[-1] if acting.size else -1))
        dlg = LadderDialog(self, int(m.sum()), float(run.fs),
                           measured_input=measured, n_free=int(after.sum()))
        if dlg.exec() != QDialog.Accepted:
            return
        try:
            st, agree, free, n_runs = dlg.settings()
        except ValueError as e:
            QMessageBox.warning(self, 'Check the ladder settings', str(e))
            return
        if st['network']:
            import importlib.util
            if importlib.util.find_spec('torch') is None:
                QMessageBox.warning(
                    self, 'PyTorch not installed',
                    'The network needs PyTorch:\n\n    conda install -n cvapy -c conda-forge pytorch')
                return
        if free:
            if acting.size > 0.01 * m.sum() and measured:
                QMessageBox.warning(
                    self, 'The excitation acts throughout',
                    'A responses-only ladder is for a free decay. This '
                    'window has excitation all along it.')
                return
            m = after
        from cva_ladder import rung_factors
        if not rung_factors(int(m.sum()), st['lags'], st['window']):
            QMessageBox.warning(
                self, 'Window too short',
                f'The window holds {int(m.sum())} samples; the ladder '
                f'needs four windows of {st["window"]} samples.')
            return
        n_runs = len(rung_factors(int(m.sum()), st['lags'],
                                  st['window'])) * len(st['lags'])
        U = None if free else U_all[m]
        Y = np.asarray(run.datout, float)[m]
        names = list(getattr(run, 'out_names', None) or [])
        if len(names) != Y.shape[1]:
            names = None

        self._fail_title = 'Ladder failed'
        self.append_log('\n' + '=' * 62)
        self.append_log(f'  Ladder of models — {t[m][0]:.4f} to '
                        f'{t[m][-1]:.4f} s, {int(m.sum())} samples, '
                        f'{Y.shape[1]} responses'
                        + (', responses only' if free else ''))
        self.append_log('  ' + ', '.join(f'{k}={v}' for k, v in
                                         {**st, **agree}.items()))
        self.append_log('=' * 62)
        for b in (self.btn_run, self.btn_preview, self.btn_plots,
                  self.btn_nl, self.btn_nn, self.btn_lad):
            b.setEnabled(False)
        self.btn_stop.setEnabled(True)
        self.progress.setValue(0)

        self.thread = QThread(self)
        self.worker = LadderWorker(t[m], U, Y, float(run.fs), st, agree,
                                   Path(p['data_file']).stem, names, n_runs)
        self.worker.moveToThread(self.thread)
        self.thread.started.connect(self.worker.execute)
        self.worker.done.connect(self.on_ladder_done)
        self.worker.failed.connect(self.on_failed)
        self._last_status = None
        self._poll.start()
        self.thread.start()

    @Slot(object)
    def on_ladder_done(self, result):
        self._teardown_thread()
        self.btn_plots.setEnabled(self.run_obj is not None)
        if result is None:
            return
        self._lad = result
        self.build_figures(select=self.LADDER_TAB)

    # ------------------------------------------------------------------
    def _model_jobs(self, run, clust, ms, p, prefix=''):
        """The plots drawn from a set of local models: the sweep's, or the
        network's (prefix 'NN ')."""
        jobs = []
        has = bool(run.windows)
        if p['plot_significance'] and has:
            jobs.append(('Significance', lambda: run.plot_significance(
                z_threshold=p['z_threshold'] or None, dpi=p['dpi'])))
        if p['plot_freq_deviation'] and has:
            jobs.append(('Freq deviation',
                         lambda: run.plot_frequency_deviation(
                             band_half=p['band_half'],
                             ma_window=p['ma_window'], dpi=p['dpi'])))
        if p['plot_reconstruction'] and has:
            jobs.append(('Reconstruction', lambda: run.plot_reconstruction(
                channel=p['channel'], dpi=p['dpi'])))
        if p['plot_iterated'] and has:
            jobs.append(('Free run' if prefix else 'Iterated pred.',
                         lambda: run.plot_iterated_prediction(
                             channel=p['channel'], iter_K=p['iter_K'],
                             iter_stride=p['iter_stride'], dpi=p['dpi'])))
        if p['plot_clusters'] and clust is not None:
            jobs += [
                ('PCA variance', lambda: clust.plot_pca_variance(dpi=p['dpi'])),
                ('Regime test',  lambda: clust.plot_elbow(dpi=p['dpi'])),
                ('Regimes',      lambda: clust.plot_regime_timeseries(dpi=p['dpi'])),
                ('z-plane',      lambda: clust.plot_eigenvalues_zplane(dpi=p['dpi'])),
                ('Cluster ampl.', lambda: clust.plot_cluster_amplitude(dpi=p['dpi'])),
                ('PCA scatter',  lambda: clust.plot_pca_scatter(dpi=p['dpi'])),
                ('Modal levels', lambda: clust.plot_modal_levels(
                    channel=p['channel'], dpi=p['dpi'])),
                ('Conditions',   lambda: clust.plot_conditions(dpi=p['dpi'])),
            ]
        if p['plot_modes'] and ms is not None:
            jobs += [
                ('Regime modes', lambda: ms.plot_regime_comparison(dpi=p['dpi'])),
                ('Modes/cluster', lambda: ms.plot_per_cluster(dpi=p['dpi'])),
                ('Mode magnitude', lambda: ms.plot_magnitude_overlay(dpi=p['dpi'])),
            ]
        return [(prefix + t, fn) for t, fn in jobs]

    def build_figures(self, *_, select=None):
        if self.run_obj is None:
            return
        try:
            p = self.params.values()
        except ValueError as e:
            QMessageBox.warning(self, 'Check parameters', str(e))
            return

        QApplication.setOverrideCursor(Qt.WaitCursor)
        self.statusBar().showMessage('Building figures …')
        try:
            for f in self._figs:
                plt.close(f)
            self._figs = []
            self.tabs.clear()

            run, clust, ms = self.run_obj, self.clust_obj, self.ms_obj
            has_cva = bool(run.windows)
            jobs = []
            th_fig = None

            window = self._window_from(p, run)
            if p['plot_time_history'] and run.datout is not None:
                jobs.append(('Time history', lambda: run.plot_time_history(
                    in_ch=p['th_in_ch'], max_out=p['th_max_out'],
                    window=window, dpi=p['dpi'])))
            if p['plot_psd'] and run.datout is not None:
                jobs.append(('Spectral density',
                             lambda: run.plot_spectral_density(
                                 nperseg=p['psd_nperseg'],
                                 f_max=p['psd_fmax'], dpi=p['dpi'])))
            if has_cva:
                jobs += self._model_jobs(run, clust, ms, p)
            nn_notes = []                # (tab prefix, what to say there)
            if self.nn_run is not None:
                jobs += self._model_jobs(self.nn_run, self.nn_clust,
                                         self.nn_ms, p, self.NN_PREFIX)
                if self.nn_slow is not None:
                    jobs += self._model_jobs(*self.nn_slow, p,
                                             self.NN_SLOW_PREFIX)
                    nn_notes.append((self.NN_SLOW_PREFIX,
                                     self.nn_slow[0].describe()))
                nn_notes.append((self.NN_PREFIX, self.nn_run.describe()))

            import time as _time
            self.progress.setRange(0, 100)
            for k, (title, fn) in enumerate(jobs):
                # say which page is being drawn before starting it: a page
                # can take a minute or more and the window does not
                # respond until it is done
                self.statusBar().showMessage(
                    f'Building figures — {title}  ({k + 1} of {len(jobs)})')
                self.progress.setValue(int(100 * k / max(1, len(jobs))))
                QApplication.processEvents()
                t_page = _time.time()
                try:
                    result = fn()
                except Exception:
                    self.append_log(f'[plot] {title} failed:\n'
                                    + traceback.format_exc())
                    continue
                figs = result if isinstance(result, list) else [result]
                for i, fig in enumerate(figs):
                    if not isinstance(fig, Figure):
                        continue
                    name = title if len(figs) == 1 else f'{title} {i}'
                    nn_note = next((n for pre, n in nn_notes
                                    if title.startswith(pre)), None)
                    if nn_note:
                        # say on the page itself which model it shows
                        fig.text(0.005, 0.995, nn_note, fontsize=8,
                                 color='tab:red', ha='left', va='top')
                    self._figs.append(fig)
                    self.tabs.addTab(FigureTab(fig), name)
                    if title == 'Time history':
                        th_fig = fig
                took = _time.time() - t_page
                if took >= 5:
                    self.append_log(f'[plot] {title}: {took:.0f} s')
                QApplication.processEvents()
            self.progress.setValue(100 if jobs else 0)

            # Pages from the last nonlinearity analysis, redrawn here so
            # the channel, f max and DPI settings apply to them too.
            if self._nl_res is not None:
                try:
                    from cva_report import plot_all
                    c = min(p['channel'],
                            len(self._nl_res['_names']) - 1)
                    for title, fig, _ in plot_all(
                            self._nl_res, channel=c, f_max=p['psd_fmax'],
                            dpi=p['dpi'], steps=self._nl_steps(p)):
                        self._figs.append(fig)
                        self.tabs.addTab(FigureTab(fig), title)
                        QApplication.processEvents()
                except Exception:
                    self.append_log('[plot] nonlinearity pages failed:\n'
                                    + traceback.format_exc())
            if self._sp_res is not None:
                self._show_spectra_tab(front=False)
            if self._lad is not None:
                try:
                    from cva_ladder import plot_ladder
                    L = self._lad
                    fig = plot_ladder(L['lad'], L['con'], L['trk'],
                                      L['title'], channels=L['names'],
                                      dpi=p['dpi'])
                    self._figs.append(fig)
                    self.tabs.addTab(FigureTab(fig), self.LADDER_TAB)
                    if L.get('amp') is not None:
                        from cva_coupling import plot_amplitude, select_pair
                        fig = plot_amplitude(L['amp'], L['title'],
                                             dpi=p['dpi'])
                        self._figs.append(fig)
                        # a click on the coupling grid shows that pair
                        pick = (lambda e, fig=fig, res=L['amp']:
                                select_pair(fig, res, event=e))
                        self.tabs.addTab(FigureTab(fig, on_click=pick),
                                         self.AMPLITUDE_TAB)
                except Exception:
                    self.append_log('[plot] ladder page failed:\n'
                                    + traceback.format_exc())
            if select:
                for i in range(self.tabs.count()):
                    if self.tabs.tabText(i) == select:
                        self.tabs.setCurrentIndex(i)
                        break

            self._attach_spans(th_fig)

            if self.tabs.count() == 0:
                lbl = QLabel('No figures — enable some in the Plots group.')
                lbl.setAlignment(Qt.AlignCenter)
                self.tabs.addTab(lbl, 'Figures')
            self.statusBar().showMessage(
                f'{len(self._figs)} figures')
        finally:
            QApplication.restoreOverrideCursor()

    # ------------------------------------------------------------------
    # spectra file
    # ------------------------------------------------------------------
    SPECTRA_TAB = 'Spectra file'

    def analyse_spectra_file(self):
        """Pick a file of stored spectra, say which variable is what, and
        show the coherent / non-coherent split."""
        import contextlib
        import io
        start = self.params.w['data_file'].text().strip()
        dlg = SpectraDialog(self, str(Path(start).parent) if start else '')
        if getattr(self, '_sp_path', None):
            dlg.path.setText(self._sp_path)
            dlg._load()
        if dlg.exec() != QDialog.Accepted:
            return
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            res = dlg.run()
        except Exception as exc:
            QApplication.restoreOverrideCursor()
            QMessageBox.warning(self, 'Spectra file', str(exc))
            self.append_log(f'[spectra file] {exc}')
            return
        finally:
            QApplication.restoreOverrideCursor()
        self._sp_path = dlg.path.text().strip()
        self._sp_res = res
        text = io.StringIO()
        with contextlib.redirect_stdout(text):
            res.table()
        self.append_log('\n' + '=' * 62)
        self.append_log(f'  Spectra file — {Path(self._sp_path).name}')
        chosen = ', '.join(f'{r}={k}' for r, k in dlg.roles().items() if k)
        self.append_log(f'  {chosen}')
        self.append_log(f"  {getattr(res, 'route_note', '')}")
        self.append_log('=' * 62)
        self.append_log(text.getvalue())
        self._show_spectra_tab(front=True)
        self.statusBar().showMessage(
            f'Spectra file analysed: {len(res.names)} responses')

    def _show_spectra_tab(self, front=True):
        from cva_spectra import plot_record
        for i in reversed(range(self.tabs.count())):
            w = self.tabs.widget(i)
            if (self.tabs.tabText(i) == self.SPECTRA_TAB
                    or (isinstance(w, QLabel)
                        and self.tabs.tabText(i) == 'Figures')):
                self.tabs.removeTab(i)
        try:
            fig = plot_record(self._sp_res)
        except Exception:
            self.append_log('[plot] spectra file page failed:\n'
                            + traceback.format_exc())
            return
        self._figs.append(fig)
        i = self.tabs.addTab(FigureTab(fig), self.SPECTRA_TAB)
        if front:
            self.tabs.setCurrentIndex(i)

    # ------------------------------------------------------------------
    # analysis window
    # ------------------------------------------------------------------
    @staticmethod
    def _window_from(p, run):
        """(t_start, t_end) to shade, filling blanks from the record."""
        if p['t_start'] is None and p['t_end'] is None:
            return None
        lo = float(run.time[0]) if p['t_start'] is None else p['t_start']
        hi = float(run.time[-1]) if p['t_end'] is None else p['t_end']
        return (lo, hi)

    def _attach_spans(self, fig):
        """Let the window be dragged out on any panel of the time history."""
        self._spans = []
        if fig is None:
            return

        def on_select(lo, hi):
            if hi > lo:
                self.params.set_window(lo, hi)

        for ax in fig.axes:
            self._spans.append(SpanSelector(
                ax, on_select, 'horizontal', useblit=False,
                props=dict(alpha=0.25, facecolor='seagreen'),
                drag_from_anywhere=True))

    @Slot()
    def on_suggest(self):
        if self.run_obj is None or self.run_obj.datout is None:
            QMessageBox.information(
                self, 'Load a record first',
                'Press Load record first — Suggest needs to see the '
                'signals before it can pick a window.')
            return
        kind = self.params.w['signal_type'].currentText().lower()
        # Keep the suggestion to a sweep worth starting. A stationary record
        # would otherwise be offered whole, which on a 20 s 10 kHz record is
        # 200 000 windows.
        lags = self.params.w['lags'].value()
        stride = max(1, self.params.w['eval_stride'].value())
        budget = SUGGEST_MAX_WINDOWS * stride + lags
        t0, t1 = cva_record.suggest_window(
            self.run_obj.time, self.run_obj.inputd, self.run_obj.datout,
            kind=None if kind == 'auto' else kind, max_samples=budget)
        st = cva_record.classify(self.run_obj.inputd, self.run_obj.datout)
        n_sel = int(((self.run_obj.time >= t0)
                     & (self.run_obj.time <= t1)).sum())
        note = (f'  (capped at {SUGGEST_MAX_WINDOWS} windows)'
                if n_sel >= budget else '')
        self.append_log(f'Suggested window {t0:.5f} .. {t1:.5f} s   '
                        f'({st}){note}')
        self.params.set_window(t0, t1)

    @Slot()
    def refresh_window_view(self):
        """Redraw just the time history after the window changed."""
        if self.run_obj is None or self.run_obj.datout is None:
            return
        idx = next((i for i in range(self.tabs.count())
                    if self.tabs.tabText(i) == 'Time history'), None)
        if idx is None:
            return
        try:
            p = self.params.values()
        except ValueError:
            return
        old_tab = self.tabs.widget(idx)
        try:
            fig = self.run_obj.plot_time_history(
                in_ch=p['th_in_ch'], max_out=p['th_max_out'],
                window=self._window_from(p, self.run_obj), dpi=p['dpi'])
        except Exception:
            self.append_log('[plot] Time history failed:\n'
                            + traceback.format_exc())
            return
        if getattr(old_tab, 'fig', None) is not None:
            if old_tab.fig in self._figs:
                self._figs.remove(old_tab.fig)
            plt.close(old_tab.fig)
        self._figs.append(fig)
        self.tabs.removeTab(idx)
        self.tabs.insertTab(idx, FigureTab(fig), 'Time history')
        self.tabs.setCurrentIndex(idx)
        self._attach_spans(fig)

    # ------------------------------------------------------------------
    def save_figures(self):
        if not self._figs:
            QMessageBox.information(self, 'Nothing to save', 'No figures yet.')
            return
        d = QFileDialog.getExistingDirectory(self, 'Save figures to')
        if not d:
            return
        dpi = self.params.w['dpi'].value()
        out = Path(d)
        for i in range(self.tabs.count()):
            tab = self.tabs.widget(i)
            if not isinstance(tab, FigureTab):
                continue
            # no characters a Windows file name cannot hold (':' and others)
            safe = ''.join(c for c in self.tabs.tabText(i).replace(' ', '_')
                           if c.isalnum() or c in '_-')
            path = out / f'{i:02d}_{safe}.png'
            tab.fig.savefig(path, dpi=dpi, bbox_inches='tight')
            self.append_log(f'  Saved: {path.name}')
        self.statusBar().showMessage(f'Saved {len(self._figs)} figures to {out}')

    # ------------------------------------------------------------------
    def closeEvent(self, event):
        if self.thread is not None:
            r = QMessageBox.question(
                self, 'Pipeline running',
                'The pipeline is still running. Quit anyway?')
            if r != QMessageBox.Yes:
                event.ignore()
                return
            self.worker.request_stop()
            self.thread.quit()
            self.thread.wait(3000)
        event.accept()


def _kernel_runs_qt() -> bool:
    """True inside an IPython console (Spyder, Jupyter) whose own event loop
    already drives Qt (Spyder's Qt graphics backend, %matplotlib qt)."""
    import builtins
    get_ipython = getattr(builtins, 'get_ipython', None)
    kernel = getattr(get_ipython(), 'kernel', None) if get_ipython else None
    return getattr(kernel, 'eventloop', None) is not None


_windows = []          # keeps a window alive when main() returns without exec


def main():
    # A console such as Spyder's keeps one QApplication for the whole session
    # (and its Qt graphics backend makes one before we start): use it, as
    # Qt allows only one, so that the GUI can be run again from the console.
    app = QApplication.instance() or QApplication(sys.argv)
    app.setApplicationName('CVApy')
    in_console = hasattr(__import__('builtins'), 'get_ipython')

    if not in_console:
        # Qt's event loop would otherwise swallow Ctrl+C in the launching
        # terminal; the idle timer gives Python a chance to run the handler.
        # (Not in a console: there Ctrl+C belongs to the console.)
        signal.signal(signal.SIGINT, lambda *_: app.quit())
        sigint_timer = QTimer()
        sigint_timer.start(200)
        sigint_timer.timeout.connect(lambda: None)

    win = MainWindow()
    win.show()
    if in_console and _kernel_runs_qt():
        # The console's event loop runs the window; the prompt stays free.
        _windows.append(win)
        return win
    code = app.exec()             # until the window is closed
    if not in_console:
        sys.exit(code)
    return None


if __name__ == '__main__':
    main()
