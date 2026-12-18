# CVApy

Local Canonical Variate Analysis (LCVA) for nonlinear structural system
identification. Fits a local linear state-space model in each sliding window of
a response record, tracks the modes of those models from window to window,
tests whether the tracks show one dynamical regime or two, and extracts
physical mode shapes for each.

## Environment

CVApy has its own conda environment, separate from `rattlesnake` / `rattlesnake4`:

```bash
conda activate cvapy
```

To recreate it from scratch:

```bash
conda create -y -n cvapy --override-channels -c conda-forge python=3.13 numpy scipy scikit-learn h5py matplotlib joblib pyside6 pytorch pytest spyder-kernels=3.1
```

`--override-channels` keeps conda to conda-forge; without it, Anaconda and
Miniconda also consult Anaconda's own channel and stop to ask for its Terms of
Service. `spyder-kernels` is needed only to run CVApy from Spyder, and its
version must match Spyder's (3.1 for Spyder 6.1). On Windows, or anywhere
without an NVIDIA card in use, write `"pytorch=*=cpu*"` in place of `pytorch`:
it is the same PyTorch without the multi-gigabyte CUDA libraries, which CVApy
does not use.

Verified with Python 3.13.18, numpy 2.5.4, scipy 1.18.1, scikit-learn 1.9.1,
h5py 3.16.0, matplotlib 3.11.2, joblib 1.6.0, PySide6 6.11.3, PyTorch 2.15.0.

PyTorch is needed only for the neural network fit. Take it from conda-forge
as above (to add it to an existing environment:
`conda install -n cvapy -c conda-forge pytorch`). Do not `pip install torch`
into this environment: the pip build brings its own OpenMP library and
`import torch` then aborts.

### Setting up on another computer

**Windows:** follow [`docs/INSTALL_WINDOWS.md`](docs/INSTALL_WINDOWS.md), a
step-by-step guide from a bare computer to the GUI, scripts and Spyder,
with a troubleshooting table.

Elsewhere, nothing here needs more than Python and the packages above.

1. Install Miniforge (<https://conda-forge.org/download/>), or Miniconda or
   Anaconda, and Git.
2. Get the code (or copy the folder across; `results/` is not needed):

   ```bash
   git clone https://github.com/githunter333/CVApy.git
   cd CVApy
   ```
3. Create the environment with the `conda create` line above, then
   `conda activate cvapy`.
4. Check it: `python check_install.py` checks each package, PyTorch and Qt,
   and writes a report on the sample record to `results/check_install/`; its
   last line says whether everything passed. `python -m pytest tests -q`
   runs the full suite and should end with every test passed.

To analyse your own data see *Running the nonlinearity analyses on your own
data* below.

A user's guide for the GUI, with installation steps for Windows and for a
Mac, is in `docs/CVApy_Users_Guide.docx` (source beside it).

## Running

**GUI** — parameter panel, tabbed figures, live log, with the CVA pipeline
and the nonlinearity analyses each on a worker thread:

```bash
conda activate cvapy && python cva_gui.py
```

From Spyder, with its interpreter set to the `cvapy` environment, open
`cva_gui.py` and press F5. With Spyder's *Inline* graphics backend the
console waits until the window is closed; with *Automatic* or *Qt* it stays
free. The GUI can be run again in the same console (see
`docs/INSTALL_WINDOWS.md`, section 7).

Picking a record (Browse …, or File ▸ Open Data Record) inspects it at once —
header rows, delimiter, channel names and units, whether there is a time column,
and whether an `in`/`out` sibling exists on disk — and fills the **Record**
panel from what it finds. Each column gets a role (Time / Excitation / Response
/ Ignore) that can be changed; `fs` and `decimate` sit under the table.

The record then loads in full and appears as two tabs: the **time history** and
the **spectral density**. A record with no time column — the `in.dat`/`out.dat`
pairs — cannot be read until you give it a rate, so it waits: type one into
`fs` and press Enter. The analysis window is chosen from the time history —
drag across any panel to set it, type `t start` / `t end` by hand, or press
**Suggest**, which picks a window to suit the detected signal type: a transient
gets its impact and ringdown, a stationary record gets as much as
`SUGGEST_MAX_WINDOWS` (5000) windows will cover, since for a stationary record
only the length matters and not where it starts. **Sweep
size** keeps a running count of the samples and CVA windows the current
settings imply, and warns when a sweep would run for hours or is too short to
fit `neighbors + lags`.

**Run Pipeline** applies the window and reuses the already-parsed arrays rather
than reading the files again. The status bar carries the live stage, window
count and ETA; the progress bar runs 0–55 % over the CVA sweep (serial *and*
parallel), then 60 % clustering, 85 % mode shapes.

**Stop** is checked once per window, so a sweep gives up within one window
instead of at the end of the stage; partial results are discarded. Ctrl+C in
the launching terminal also quits. If the window is ever wedged beyond that,
`pkill -f cva_gui.py`.

Every panel on every page has light gridlines (added by `add_grids` in
`cva_gui.py` where the plotting code drew none); the title of the amplitude
page names the coupled pairs of modes, or says none was found.

Text on a page is kept from running together (`fit_titles` in
`cva_gui.py`): a panel title wider than its panel is wrapped, crowded tick
labels are slanted, and the panels are moved until the page title and the
labels of the row above are clear.

**Zooming** — on any page, the mouse wheel zooms the panel under the cursor,
about the cursor; hold `x` or `y` to zoom that direction alone (on a page
tall enough to scroll, the wheel scrolls the page and Ctrl+wheel zooms).
Double-click a panel to open it alone in a window of its own, which can be
sized and zoomed freely; it is a copy of the panel as it stands. The toolbar
above each page has the zoom box, pan, back and home as before.

**Script** — edit the settings block at the top of `run_cva_pipeline.py`
(`RESPONSE_FILE` for a paired record, `DECIMATE`, `T_START` / `T_END`, and
`PLOT_TIME_HISTORY` / `PLOT_PSD` for the same two pre-sweep figures), then:

```bash
conda activate cvapy && python run_cva_pipeline.py
```

## Records

`cva_record.py` opens three shapes of record without being told which is which:

| shape | where | what it needs |
|---|---|---|
| combined, with a time column | PicoScope exports (`Time / Channel A …`, 3-line header), `*_cva.txt` | nothing — the rate comes from the time column |
| combined, no time column | single-column drive waveforms | a sample rate |
| **paired** `<base>in.dat` / `<base>out.dat` | `nldata`, `r6dof` | a sample rate; the sibling is found on disk |

`sniff_record()` reads a probe of the file, never all of it, and reports the
header depth, delimiter, channel names and units, column count, sample count,
and whether column 0 is a uniformly sampled time vector (which also gives fs).
A file written as one enormous row — `din.dat` is 100 001 columns on one line —
is recognised as a single channel and transposed.

Pairing covers the spellings in use: `in`/`out` at the end of the stem
(`r6dofcubic2in`), `input`/`output` (`ainput2`), and `in`/`out` before a suffix
(`icein38e`). Candidates are always checked against the disk, so a stem that
merely contains `in` is never mistaken for a pair.

Where a paired excitation is longer than its response — `mdofpulsein.dat` has
200 000 samples against `mdofpulseout.dat`'s 10 001 — it was simulated at a
finer time step, so it is decimated by the length ratio and both are trimmed to
the shorter. This is the step `saveformatteddata.m` and `r6dofcvaformatter.py`
did by hand; writing a `_cva.txt` intermediate is now optional rather than a
precondition.

**Sample rate.** `fs = 0` (or blank) means *take it from the time column*,
which is what 200 of the 203 records here carry. A non-zero `fs` overrides the
time column and logs a warning when the two disagree — worth reading, since a
record read at the wrong rate reports every frequency wrong by that factor.

**Decimation and window.** `decimate` is applied first, in stages for large
ratios (20 becomes 5 then 4), using the same order-8 Chebyshev filter run
forwards and backwards that MATLAB's `decimate` uses. `t_start` / `t_end` then
cut the analysis window, keeping the record's own clock, so a window on a
pre-triggered record is written in that record's negative-time terms.

Most of these records need a window rather than wanting one: 10 s at 10 kHz is
100 000 samples, which is ~100 000 CVA windows at `eval_stride = 1`, and 157 of
200 records begin before the trigger, so their opening stretch holds no
excitation at all.

Sample record: `bltimedatashort.txt` (3001 samples, 17 outputs, 1 input, 3200 Hz).

**UFF / UNV files** (`cva_uff.py`). The time histories in dataset 58, text
or binary (58b), are read as one record: the rate from the abscissa step,
channel names from node and direction (`37X+`), units from the ordinate,
and channels the file marks as a force (data type 13, or units such as lbf
or N) set to Excitation. Spectra and frequency responses in the same file
are skipped; when time histories differ in length or rate the largest
matching group is used, and the record panel says how many were left out.
A file with no extension is recognised by its first two lines (`K160T` in
the bridge column data). A force in one file and a response in another
(`ModalData(+1Y_TIME).uff`, `+2Y_TIME.uff`) are opened as a pair: the force
file as the record, the response file under "Paired with".

## Pipeline

| Stage | Class | Output |
|---|---|---|
| 1 | `CVARun` (`cva_run.py`) | windowed CVA, eigenvalue significance, prediction error → `<stem>_cva.h5` |
| 2 | `CVAPhiCluster` (`cva_phi_cluster.py`) | mode tracks → one state or two → `<stem>_clusters.h5` |
| 3 | `CVAModeShapes` (`cva_mode_shapes.py`) | physical mode shapes per cluster → `<stem>_modes.h5` |

`cva_core.py` holds the MATLAB translation (`delaybuild`, `reduce_matrix`,
`cvaonestep`). `cva_diagnostics.py` adds cross-run comparisons.
`cva_plotting.py` controls figure display policy.

Each stage saves to and loads from HDF5, so any stage can be re-run without
recomputing the ones before it — in the GUI, untick the stage; in the script,
set `RUN_CVA` / `RUN_CLUSTER` / `RUN_MODES` to `False`.

### Key parameters

| name | meaning |
|---|---|
| `lags` | window length in samples. 16 = fast, 64 = better frequency resolution |
| `tol` | SVD rank tolerance. 1e-3 loose, 1e-4 recommended, 5e-5 tight |
| `neighbors` | windows used in each local fit. 200 fast, 960 better conditioned |
| `neighbor_mode` | how those windows are chosen: `shape`, `time` or `level` (below) |
| `use_input` | `True` (default) fits each local model with the input history; `False` is the original output-only fit |
| `eval_stride` | evaluate every Nth window. 1 = every window |
| `decimate` | 1 = none. Applied before the window; divides fs |
| `t_start` / `t_end` | analysis window in seconds. None = the whole record |
| `n_jobs` | 1 = serial, -1 = all cores (verified bit-identical to serial) |
| `f_min` / `f_max` | frequency band for clustering and mode shapes |
| `n_clusters` | 0 = decided by the regime test (one or two); k > 0 forces k groups |

### What each local model is fitted from

`neighbor_mode` sets which windows of the record go into the model at each
point of the sweep. All three use `neighbors` windows.

| choice | windows used | suits |
|---|---|---|
| `shape` | those whose response history looks most like the current one, anywhere in the record (the original choice) | behaviour that depends on the instantaneous motion |
| `time` | those nearest in time | a structure that changes during the record: something working loose, a joint that switches state |
| `level` | those at the nearest response level (rms over `level_sec`, default 4 × `lags` samples), anywhere in the record | stiffness or damping that depends on amplitude |

On a simulated chain whose joint switches between two states every few
seconds, only `time` separates the states; `shape` and `level` each mix the
two and report the average.

### The input in the fit

With `use_input=True` the input over each window, aligned sample for sample
with the responses, is removed from the past and future blocks before the
canonical step and included in the fit of Φ. The poles of Φ are then those
of the structure. The original fit appended a single input sample taken from
the start of the window and stored the output-only Φ, so its poles were those
of the structure driven by an input the model could not see.

On a simulated linear six-mass chain (true third mode 471.49 Hz, 1.57%
damping) the original fit gives 473.6 ± 3.8 Hz and 1.7 ± 2.0% from window to
window; with the input history it gives 471.49 ± 0.02 Hz and 1.57 ± 0.003%,
and the model order comes out as 12, twice the number of modes. That case is
ideal (the input is known exactly); on measured records the gain is smaller.

The input history is cut short automatically if it would need more than a
quarter of the neighbours (several inputs with long windows). Result files
written before this option load as `use_input=False`.

### Model order as an indicator

With the input history in the fit, a linear structure needs two states per
excited mode and no more. Response the input does not account for
(harmonics, modes rung above the excitation band, impacts) needs extra
states. Each window records the order its own data supports at `tol`
(`rank_auto`), and `run.order_report(baseline=linear_run)` prints the
median, its spread, the quietest and loudest thirds of the record, and the
excess over a linear record of the same structure. Compare only runs with
the same `lags`, `tol` and `neighbors`.

When `ranklock` is 0 the fits use the median order supported by 25 windows
spread across the record. (It used to be whatever the first window
supported.)

`run_r6dof_sweep.py` runs the sweep on the simulated six-mass records with
all three neighbour choices and writes tables and figures to
`results/sweep/`: order against the linear baseline, each mode against
response level, how often each mode is found from quiet to loud
windows. Against time it draws one graph per mode: frequency and damping
(`sweep_time_<record>.png`) and the mode's rebuilt acceleration at the
mass where it is largest (`sweep_modal_<record>.png`, from
`CVAPhiCluster.modal_history()`, which splits each window's state into
modal coordinates and returns every tracked mode's part of the measured
response sample by sample). Level, order and every pole against time are
on `sweep_time_detail_<record>.png`. The script tracks a mode when
its pole is in 20% of the windows (`PERSISTENCE`; the tracker's own default
is 50%), so bands that appear only at some levels get a track. A mode that moves more than `match_tol` (3%) from its median
frequency drops out of its track, so a strongly hardening mode shows as
"found" less often at high level.

### Conditions: what the local models contain

The regime test asks whether one mode's frequency takes two values. A
system can also change in a different way: the same modes keep their
frequencies, but the model needs more states, and more modes, in some
stretches of the record than in others. A dead zone does this: at low
amplitude the system sits inside the gap and behaves as a different linear
system.

`CVAPhiCluster.fit()` therefore also runs `content_conditions()`, which
classifies each window by two things a linear system keeps fixed under
random excitation: the number of states the window supports and the set of
tracked modes present in it. (How the response is shared between the modes
is not used; that moves with the excitation even in a linear system.)

- **Two conditions** are reported when the order is two-valued: two groups
  of windows, each at least 15% of the record, centres apart by at least 2
  states and 25%, with few windows in between. The conditions are named
  quieter and louder when they follow the response level.
- Modes that **come and go in stretches** (runs at least 2.5 times as long
  as chance would give) are listed and help label the windows. On their
  own, with no change of order, they are a note and not a second condition.
- An order that varies over a range without two groups is reported as one
  condition with that range.

Use neighbours by `time` for this; the other neighbour choices mix
stretches of the record. The verdict is in `clust.content['verdict']`.

Three pages show the behaviour against time, in the GUI (tabs "Modal
levels" and "Conditions") and from `run_r6dof_sweep.py`:

- `plot_conditions()`: response level, model order and a mark for each
  mode present in each window, coloured by condition
  (`sweep_conditions_<record>.png`).
- `plot_modal_levels(channel)`: for one response, the measured signal, its
  spectrogram, and the level of every tracked mode on one graph
  (`sweep_levels_<record>.png`). Levels come from `modal_history()`.

On the r6dof records the linear ones read one condition and the dead zone
reads two: quieter, 56% of the time, order 19, with the 678, 746 and 915 Hz
modes present; louder, 44%, order 8.

### One model in place of the local ones

`cva_global.GlobalModel` stores, for each tracked mode, how its frequency,
damping, shape and presence depend on the local response level, and how the
model order does (straight lines in log level; presence as a probability).
Given the level in a window it returns that window's modes without fitting
anything there.

```python
from cva_global import GlobalModel, cluster_arrays
d = cluster_arrays(clust)                  # per-window quantities
gm = GlobalModel.from_cluster(clust, train=d['time'] < 40)
pred = gm.predict(d['log_level'])          # freq, zeta, presence, shapes, order
rows = gm.score(clust, test=d['time'] >= 40)
```

`degree=0` gives a single linear model, the baseline. `run_r6dof_global.py`
fits on the first 40 s of each r6dof record and predicts the last 20 s. On
the cubic record the level model predicts the hardening modes' frequencies
and the order better than the single model (175.9 Hz mode: 0.68 against
1.66 Hz); on the dead zone record it predicts the order and which modes are
present (order: 3.6 against 7.2 states); on the linear records the two are
identical. Most of the remaining error is the window-to-window scatter of
the direct fits. Predictions outside the levels the fit saw are held at the
end values.

### The space each local model uses

`cva_subspace` compares windows by the space their local models read from
the past block, with no mode tracking. `run_r6dof_subspace.py` runs it on
the r6dof records.

- `occupied_dimension(run)`: the number of directions of the past block
  holding 99.9% of its variance over the whole record. One SVD, no model.
  On the r6dof records it ranks them almost as the sweep's model order
  does (linear 6, 10% tension loss 10, dead zone 19, cubic 20, cubic ss 24,
  80% tension loss 26, cubic s 28).
- `window_subspaces`, `containment`: how far the smaller of two windows'
  spaces lies inside the larger (1 = inside). In the dead zone record the
  loud windows' 6 directions lie inside the quiet windows' larger spaces to
  0.999: the two conditions are nested, a common core with directions
  added when quiet.
- Compare whole spaces only. A part of a window's space (its first few
  directions) moves with the excitation even in a linear record, so maps
  made from windows cut to a common size overstate differences.

### How the regimes are found

Each window's Φ is in that window's own state basis, so the entries of two Φ
matrices cannot be compared, and clustering them splits even a linear record
into several groups. `CVAPhiCluster` now works on the frequencies of the
modes that persist from window to window:

1. reference modes are the frequencies at which at least half the windows
   have a pole;
2. each window's poles are matched to them, one frequency and damping track
   per mode;
3. each track, after its smooth trend with response level is removed, is
   tested for two separate clusters (the test of `cva_regimes.py`:
   separation of 3 or more, a clear gap, 15% of windows in each, at least
   0.1% apart in frequency).

A linear record, or one whose modes simply follow the level, reads as one
state; `regime_B` is then the same cluster as `regime_A`. The "Regime test"
page (`plot_elbow`) shows every mode's separation.

## Nonlinearity indicators from spectra

`cva_spectra.py` is the first look at a record, before any model is fitted.
It splits each response's spectral density into the part linearly related to
the input (coherent) and the part that is not, measures the energy above the
excitation band, and reports skewness and excess kurtosis with standard
errors.

```python
from cva_spectra import analyze_record, plot_record, plot_comparison
res = analyze_record(inputd, datout, fs, label='0 dB')
res.table()
plot_record(res)                    # one record
plot_comparison([low, res])         # test levels, or baseline against case
```

With several inputs the coherence is the multiple coherence. Channels marked
*resolution-limited* have a resonance narrower than the frequency resolution;
their non-coherent share is an upper bound, so pass a longer `nperseg` or
judge them against a linear or low-level record of the same system.

`run_r6dof_spectra.py` runs it over the simulated six-mass records and
writes the figures to `results/step1/`. Those records are sampled at
2500 Hz, and the base acceleration actually applied is column 7 of each
`...out.dat` file.

## The non-coherent response in time

`cva_residual.py` turns the non-coherent part into a time history: the
measured input is passed through the estimated frequency response and the
result subtracted from the measured response. What is left shows *when* the
nonlinearity acts.

```python
from cva_residual import noncoherent_history, plot_residual, track_residual
rr = noncoherent_history(inputd, datout, fs, label='0 dB')
rr.table()                      # share, kurtosis, level exponent per channel
plot_residual(rr, channel=3)    # five views of one channel
track_residual(rr).summary()    # frequency and damping of the residual's peaks
```

The level exponent says whether the residual grows faster than the response
(positive, cubic-like), in step with it (tension/compression), or matters
most at low level (negative: free play). Its sign and ordering are reliable;
its size is understated, because the residual rings on after the level that
caused it has passed.

`run_r6dof_residual.py` writes these for the six-mass records to
`results/step2/`.

## Modes against level, and peaks above the excitation band

`cva_level.py` sets each tracked in-band mode's frequency and damping
against the response level in the same block. A linear system gives flat
lines; several records of one system (test levels) can share the axes.

```python
from cva_level import track_in_band, level_dependence, plot_level
trk = track_in_band(time, inputd, datout, fs, band_top)
lv = level_dependence(trk, label='0 dB')
lv.table()                      # % change per doubling of level, with s.e.
plot_level([lv_low, lv])
```

`cva_bands.py` takes each response peak above the excitation band and gives
its band-limited time history and envelope at every channel, its frequency
and apparent damping block by block, which channels carry it, and how its
level moves against the in-band level.

```python
from cva_bands import analyze_bands, plot_band
bb = analyze_bands(datout, fs, band_top=416.0, label='dead zone')
bb.table()
plot_band(bb, 0)
bb.bands[0].signal              # (N, n_out) time history of that band
```

Bands are found from the spectrum, or passed as `bands=[(centre, half), ...]`.
On synthetic modes of known properties the frequency reads within about
0.3% and the damping within about 5%. On real nonlinear records the damping
is *apparent*: frequency wander within a block reads as extra damping, so
the page also shows the value from the spectral peak width.

`run_r6dof_level_bands.py` writes both for the six-mass records to
`results/step3/`.

## Frequency coupling, and one state or two

`cva_hos.py` asks which frequencies are phase-locked to which. Quadratic
coupling (bicoherence: f1 and f2 locked to f1 + f2) marks an asymmetric
nonlinearity such as stiffness that differs in tension and compression.
Cubic coupling (f1, f1 and f2 locked to 2 f1 + f2) without quadratic marks
a symmetric one: a cubic spring, free play. Each cell is judged against its
own floor, worked out from the record itself.

```python
from cva_hos import analyze_hos, plot_hos
hh = analyze_hos(datout, fs, band_top=416.0)
hh.table()                  # per channel: asymmetric, symmetric or none
hh.pair_table(3)            # coupling at the in-band mode pairs
plot_hos(hh, channel=3)
```

Keep the frequency resolution no finer than the width of the modes
(`nperseg`); a mode spread over several bins reads weaker.

`cva_regimes.py` tests whether the system has two states at the same
response level (coexisting attractors) or one state that merely looks
different in the loud and quiet stretches of the record. It removes the
level dependence from each in-band mode frequency and from the non-coherent
level, and looks for two separated, persistent clusters in what is left.

```python
from cva_level import track_in_band
from cva_regimes import analyze_regimes, plot_regimes
rg = analyze_regimes(track_in_band(time, inputd, datout, fs, band_top), rr)
rg.summary()                # verdict, and each state's frequencies and damping
plot_regimes(rg)
```

`run_r6dof_hos.py` and `run_r6dof_regimes.py` write these for the six-mass
records to `results/step4/` and `results/step5/`.

### All of it in one call, and in the GUI

`cva_report.py` runs every analysis above on one record:

```python
from cva_report import full_report
full_report(inputd, datout, fs, 'results/mytest', names=channel_names,
            channel=3)          # writes the pages and tables.txt
```

`run_blockhead.py` does this for the Area III 6-DOF blockhead test, with the
six table motions as inputs:

```bash
python run_blockhead.py            # the 12 "target" channels on the block
python run_blockhead.py --full     # all 24 block channels
python run_blockhead.py --nut      # lower nut accelerometer, A10
python run_blockhead.py --base     # base plate corners, A1-A4
```

Several options can be given together. The six inputs are computed from the
base plate channels, so with `--base` the non-coherent figures are low by
construction; skewness, kurtosis, out-of-band energy and coupling do not
depend on the inputs.

`run_blockhead_time.py` asks a separate question of the same test: does the
spectral density change during the record? It splits the record into 1 s
blocks and, for all 45 channels, compares the power in three frequency
ranges and the first third of the record against the last third.

### Running the nonlinearity analyses on your own data

The analyses need **time histories**: the control accelerometer(s) as
inputs and the response channels, sampled together at one rate.

**Spectra only.** If the time histories were not kept, the coherent /
non-coherent / out-of-band split, and nothing else, can be formed from
stored spectra:

```python
from cva_spectra import analyze_spectra, plot_record
res = analyze_spectra(freq, c_resp=Cyy, H=H, c_in=Cuu, names=names,
                      n_avg=72)
res.table()
plot_record(res, save_path='1_spectra.png')
```

It needs the response spectral density (`s_resp`, or the diagonal of the
cross-spectral matrix `c_resp`) and the coherence with the inputs: either
the (multiple) coherence itself, or the frequency responses `H` with the
input cross-spectral matrix `c_in` (`c_in[i, j] = E[u_i conj(u_j)]`, so
that the coherent part is `H c_in H^H`), or the input-to-response
cross-spectra with `c_in`. Frequency responses with input spectra alone are
not enough; they give only the coherent part.

- Out-of-band energy is reported only if the spectra run past the top of
  the excitation band. Spectra saved for control usually stop there.
- The non-coherent share depends on the frequency resolution of the stored
  spectra and is an upper bound near sharp resonances.
- With few averages per input the coherence reads high and the
  non-coherent share low; give `n_avg` and the table says so.
- Skewness, kurtosis, the residual history, level dependence, coupling and
  regimes all need time histories.

**In the GUI:** press **Analyse Spectra File …**, choose a MATLAB `.mat`
or NumPy `.npz` file, and check which variable fills each role
(frequencies, response spectral density or cross-spectral matrix,
coherence, frequency responses, input cross-spectral matrix, channel
names). The roles are guessed from names and shapes; the button stays
disabled, with the reason shown, until the choices are enough. The table
goes to the log and the page to a "Spectra file" tab. No record needs to be
loaded. From a script the same thing is `cva_spectra_file.load_arrays`,
`guess_roles` and `analyze_file`.

`python run_blockhead.py --spectra` does this for the blockhead test from
`Case01_XYZRXRYRZ_Group_Spectra.mat` and agrees with the time histories
analysed at the same 3.125 Hz resolution.

**Text files, in the GUI.** Columns of numbers, with or without a time
column and header lines, or a paired `<name>in.dat` / `<name>out.dat` (see
*Records*). Run `python cva_gui.py`, open the record, set each control
accelerometer column to Excitation in the Record panel, give the sample rate
if there is no time column, and press **Analyse Nonlinearity**.

**MATLAB `.mat` files, or anything else, in a short script.** Load the
arrays yourself and hand them to `full_report`. Save this as, say,
`run_mytest.py` in the CVApy folder and edit the four marked lines:

```python
import scipy.io as sio
from cva_report import full_report

m = sio.loadmat('/path/to/mytest.mat')           # <- your file
inputs = m['control']        # <- (samples, n_inputs) control accelerometers
responses = m['response']    # <- (samples, n_responses)
fs = 12800.0                 # <- sample rate, Hz

names = [f"ch {c + 1}" for c in range(responses.shape[1])]
full_report(inputs, responses, fs, 'results/mytest', label='my test',
            names=names, channel=0)
```

```bash
MPLBACKEND=Agg python run_mytest.py
```

(On Windows, in Command Prompt: `set MPLBACKEND=Agg` and then
`python run_mytest.py`; in PowerShell `$env:MPLBACKEND = "Agg"`. In
`'/path/to/mytest.mat'` write a Windows path with forward slashes,
`'C:/Data/mytest.mat'`, or as `r'C:\Data\mytest.mat'`.)

The pages (PNG) and `tables.txt` appear in `results/mytest/`.

- Arrays must have one **column** per channel. If yours are one row per
  channel, use `m['control'].T`.
- `channel` picks the response shown on the single-channel pages (residual
  and coupling); every table covers all channels.
- `scipy.io.loadmat` cannot read files saved with MATLAB's `-v7.3` option.
  Re-save without it, or read the file with `h5py`.
- With several inputs pass `nperseg` so that there are at least ten Welch
  segments per input (the blockhead run uses `nperseg=8192` for six inputs
  and 23 s at 12,800 Hz); otherwise the coherence reads high.
- For a text file in a script, `numpy.loadtxt` gives the array; split its
  columns into inputs and responses the same way.

In the GUI these are the **Nonlinearity analysis** group and the **Analyse
Nonlinearity** button. They need only a loaded record with an excitation
channel, not the CVA sweep, and work over the analysis window. The pages
appear as tabs after the time history and spectral density: Nonlinearity,
Residual, Level, one per out-of-band peak, Coupling and Regimes. The
single-channel pages follow the `channel` setting in the Plots group;
change it and press **Regenerate Plots**, with no need to re-run.

One window serves both jobs because they share everything up to the
analysis itself: reading the record, assigning channel roles, the sample
rate, and choosing the window. **Run Pipeline** remains the CVA sweep with
clustering and mode shapes; the two can be run in either order on the same
record.

## Is it chaotic? Under a measured random excitation

`cva_chaos.py` asks whether a randomly excited system is chaotic. The usual
tests for chaos (correlation dimension, the 0-1 test, a Lyapunov exponent
from the response alone) are built for free or periodically forced systems.
They read every randomly driven record as noise, chaotic or not. What still
has an answer is this: **driven by the same measured force, do two slightly
different starting states stay together or drift apart?** The rate at which
they part is the *conditional Lyapunov exponent* λ.

- **λ < 0**: the response is set by the force, and the starting state is
  forgotten at the rate −λ. This holds for any stable structure, however
  nonlinear (hardening spring, dead zone, joint softer in tension). A test
  repeated with the same drive gives the same response.
- **λ > 0**: the response also depends on where it started, and the
  difference grows as exp(λt). This is chaos under random forcing. A
  double-well (snap-through) oscillator driven hard enough to cross between
  its wells does this.

```python
from cva_chaos import analyze_forced_chaos, plot_chaos
ch = analyze_forced_chaos(inputd, datout, fs, label='0 dB', channels=[3])
ch.table()       # lambda (1/s) with standard error, model check, verdict
plot_chaos(ch)
```

**From one record.** A polynomial NARX model (`PolyNarx`, least squares,
numpy only) is fitted to the measured input and response. You can also pass
an already fitted `cva_nn.NarxModel` as `model=`. λ is then found in two
ways:

- `jacobian` (the default and the reference): the model is linearised at each
  *measured* state, and a small difference is carried along the record by
  those slopes.
- `twin`: two copies of the model run on the measured force from states a
  tiny distance apart (Benettin's method). This relies on the model's own
  free run staying true to the record, and on the chaotic Duffing records it
  was off by up to 40%, where `jacobian` stayed within about 10%.

The record is cut into 8 segments to give a standard error. The verdict is
*chaotic* when λ is more than two standard errors above zero, *not chaotic*
when it is that far below, and *borderline* otherwise. The answer is only as
good as the model, so the table and the page show the model check:
one-step error under 5%, and a free run on the measured force with the same
rms as the response to within 30% (`ch.model_ok`).

- **Sampling.** Measurement noise matters most when the record is finely
  sampled: the step from one sample to the next is then small beside the
  noise, and the model comes out over-damped. The record is therefore
  decimated first to about 20 samples per mean period (`decimate=`,
  `samples_per_period=`), keeping the band that holds the power. On Duffing
  records with 2% noise, 90 samples per period read λ 3-10 times too
  negative. At 20 samples per period it read within 10%.
- **Accelerometers.** The polynomial model is written in displacement,
  where the restoring force is a polynomial. Fitted to acceleration directly,
  it fails the model check. Use `integrate(accel, fs)` first (integration in
  the frequency domain, with a high-pass at a quarter of the mean frequency).
  For several channels, or a structure the polynomial does not fit, use a
  `NarxModel`.
- **Channels.** Each channel becomes a state variable of the model, so pick
  a few channels that see the nonlinear element.

**From repeated runs.** If the test can be run more than once with the same
drive signal, comparing the responses needs no model:

```python
from cva_chaos import replica_consistency
rp = replica_consistency([run1_out, run2_out, run3_out], fs,
                         inputs=[run1_in, run2_in, run3_in])
rp.verdict       # consistent / inconsistent / partly / drive not repeated
```

The consistency of the responses is compared with that of the inputs, which
is the most the responses can reach given controller repeatability and
noise. Responses that agree rule chaos out. Responses that part company
while the inputs agree show sensitivity to the starting state. Pass the runs
to `analyze_forced_chaos(..., replicas=, replica_inputs=)` to get both
checks on one page. If the two disagree, the verdict reads *conflicting*.

`cva_sim.simulate_duffing` gives Duffing records under a band-limited random
force, along with the true λ from the variational equation.
`run_duffing_chaos.py` sweeps the force on a double-well oscillator (δ = 0.1,
2% noise on force and displacement) and writes to `results/chaos/`. A weak
force keeps it in one well (λ < 0). From a force rms of about 0.2 it crosses
between the wells and λ turns positive. The jacobian estimate follows the
true value to within its error bars across the sweep. The hardening
oscillator reads λ = −0.08 against a true −0.08, and repeated runs agree to
a consistency of 1.000, where the chaotic oscillator's runs reach 0.35.

![Conditional Lyapunov exponent against force level](docs/images/chaos_sweep.png)

## Time-block tracking

`cva_block.py` answers a different question from the pipeline above: how do
frequency, damping and mode shape *evolve along the record*? It fits a short
input/output model (4 lags by default) to each contiguous block of time
(0.5 s by default, half-overlapping) and matches the poles from block to block
by frequency and mode-shape correlation, so each mode becomes one track.

```python
from cva_block import BlockConfig, BlockTracker
trk = BlockTracker.from_run(run, BlockConfig(lags=4, block_sec=0.5))
trk.summary()          # mean, block-to-block scatter, trend per mode
fig = trk.plot_tracks()
```

It reports the *effective* properties over each block. A joint that changes
state within a cycle is averaged, not resolved into its separate states.
With a single response channel there is no mode shape to reject numerical
poles, so set `freq_max` to the band of interest and use more lags (16 or so).

`cva_sim.py` simulates a six-mass chain with a joint that is softer in
tension, optionally softening along the record, and keeps the true modal
values. `tests/test_cva_block.py` scores the tracker against it:

```bash
python -m pytest tests -q
```

## Neural network fit (experimental)

`cva_nn.py` fits one model to a whole record instead of one model per window:

    y(t+1) = A x(t) + net(x(t)),   x = [past responses, past and present inputs]

`A` is the least squares linear model and `net` is a small network (three tanh
layers of 128) trained on what the linear model leaves. Training minimises the
one-step error, and `tune` (or `fit(..., steps=10)`) then continues it on the
error over a short run of the model's own predictions. It needs PyTorch (see *Environment*); nothing else in the
package does.

Local modes come from the fitted model afterwards. The slopes of the model
with respect to the past responses, taken at a point on the record, form a
local linear model, and its eigenvalues and eigenvectors give frequency,
damping and shape there. `local_modes(..., average=n)` averages the slopes
over `n` samples first, which is what makes the result comparable with a sweep
window; at a single instant the slopes are too noisy to track.

    python run_r6dof_nn.py            # all r6dof records, writes results/nn/

The script fits on the first 40 s, tests free-run prediction on the last 20 s
against the single linear model, and compares the network's local modes with
the sweep's, window by window.

Tuning over a short run. A network trained on one-step error can be accurate
one step ahead and still drift when run on its own predictions. `tune`
minimises the error over `steps` samples instead, each run started from the
measured record. Keep `steps` small (10 is used here): a system that may be
chaotic cannot be followed sample for sample over a long run by any model.
The run is lengthened in stages (2, 3, 5, 7, then `steps`), the network kept
is the best on held-out data including the starting one, and if nothing
improves the tuning repeats once with a step size 30 times smaller. Tuning
over 3 steps was unreliable in trials.

What it showed on the six-mass records (free-run error is rms error over rms
response on the last 20 s):

- Linear records: exact agreement with the linear model and the sweep.
- Free-run error at 10 ms, linear model -> one-step network -> tuned over 10:
  10% tension loss 0.040 -> 0.005 -> 0.003; dead zone 0.10 -> 0.065 -> 0.037;
  cubic 0.14 -> 0.052 -> 0.035; 80% tension loss 0.70 -> 0.20 -> 0.10;
  cubic s 0.39 -> 1.73 -> 0.24; cubic ss 5x 0.55 -> 0.85 -> 0.47.
- The one-step network drifts on cubic s and cubic ss 5x. Tuning cures that on
  cubic s. On cubic ss it only brings the network level with the linear
  model, and results there vary from run to run.
- By 0.4 s the tuning no longer helps on cubic and dead zone.
- Local modes with averaged slopes are as steady as the sweep's or steadier
  on most modes, and found in more windows. The network understates the
  level dependence of some modes (cubic 265 Hz: +0.22% per doubling of level
  against the sweep's +0.78%), and finds the two lowest dead zone modes in
  about 75% of windows against the sweep's 90% and more. Tuning changed
  prediction far more than it changed the modes.

The network in the GUI, and as a run. `cva_nn_run.py` presents a fitted
network as a `CVARun`: each window holds the network's local model there (the
averaged slopes in companion form) in the same fields a sweep window has, so
clustering, mode tracking, modal levels, conditions, mode shapes and
reconstruction all work on it unchanged.

    from cva_nn_run import fit_in_subprocess, NetworkRun
    res = fit_in_subprocess(u, y, fs, steps=10)          # fits in a child process
    run = NetworkRun.from_result(res, t, u, y, fs)
    clust = CVAPhiCluster(run); clust.fit()

In the GUI, load a record and press "Fit Network …". A dialog asks for the
lags, the length of the tuning run, the epochs, the share of the window to
fit, and the span and stride of the local models. The fit runs in a separate
process with its progress in the log, and every pipeline plot is then repeated
for the network in tabs marked "NN", beside the sweep's own. Three things
differ from the sweep's pages:

- The order is the same in every window (responses x lags), so the model
  order indicator, and the part of the conditions test that uses it, say
  nothing for a network.
- "NN Free run" replaces "Iterated pred.": the network run on its own
  predictions against the single linear model.
- The companion form keeps every pole, including heavily damped ones with no
  physical meaning; split into modal responses those are large and cancel
  each other. The GUI therefore tracks only poles with damping below 5% of
  critical for the network. A real mode the network gives negative damping
  in many windows (the lowest dead zone modes, for one) can then fall below
  the presence requirement and be missing from "NN Modal levels".

Transients, and records of responses only. A transient has no second part
like the first to test on, so the dialog's "Transient: fit the whole window"
(chosen by itself when the record is a transient) fits all of it:

- The network is chosen on short stretches held back all along the record,
  not on its last tenth, which for a transient is the quiet tail.
- The test shown on "NN Free run" is one run from the first samples to the
  end on the model's own predictions, against the measurement. Every error
  on that page is then an error on fitted data.
- The local models are taken over short spans (a tenth of the window by
  default), since a ringdown changes along its length. A frequency that
  moves as the response dies away is the level dependence.

"Responses only" fits a model with no input: the next response from the past
responses alone, for a free decay after an impact that was not measured. The
fit starts after the excitation, by the number of samples given ("start after
the impact by", 10 by default; raise it if the impact lasts longer). In code,
`fit_and_linearise(None, y, fs, transient=True, response_only=True)`.

A record with no excitation column loads as it is: mark every data column
Response. The loader then assumes a unit impulse one sample before the
response begins (`cva_record.assumed_impulse`), shows it as the excitation,
and the network dialog is set to responses only. A file with a single data
column is taken to be such a record.

"Far lags" lets the model see a few samples further back than the adjacent
lags, for a slow mode beside a fast one. With 3 lags and far lags 13, 25 the
model sees the samples 1, 2, 3, 13 and 25 back: it reaches half a cycle of a
mode with 50 samples per cycle on 5 coefficients per response, where adjacent
lags over the same span would need 25. The number of coefficients matters
when one mode modulates another. A mode modulated at a steady rate is exactly
a linear system of higher order (a carrier and its sidebands), and with enough
coefficients the linear part of the model takes that description and leaves
the network nothing to learn; the local models then show no modulation. With
few coefficients the network has to carry it. In code,
`fit_and_linearise(u, y, fs, lags=3, far_lags=(13, 25))`, or
`NarxModel.fit(u, y, fs, delays=(1, 2, 3, 13, 25))`. The local models then
cover every sample back to the furthest delay, so they have more poles than
the model has coefficients; the extra ones are not physical. It is a
compromise: on the dumbbell ringdown it was tried on, it kept a third of a
modulation that 3 adjacent lags showed in full and 16 lags did not show at all.

"Pair: a second model on a decimated copy" fits two models to the one window,
again for a slow mode beside a fast one. The first is the fit as set, at the
record's own rate; give it few lags (about 3) and it follows the fast mode and
how that mode moves within the slow cycle. The second is the same fit on a
copy of the window decimated by the factor given (low-pass filtered with no
phase shift, 20 decimated samples dropped at each end), with its own number of
lags. It gives the slow mode, its drift and its harmonics, and sees nothing
above its own half sample rate, so the two are read together. Aim for about 12
samples per cycle of the slow mode and about 16 lags; a few lags were not
enough on the records tried. The second model's pages are in tabs marked
"NN slow", each saying on the page which model it shows. On hammer ringdowns
of a jointed dumbbell (a rocking mode near 100 Hz beside an axial mode near
1200 Hz, 5 kHz, decimated by 4; four records) the first model gave the
modulation of the axial mode and the second the rocking mode within 0.6 Hz,
where no single setting gave both. In code, `fit_pair(u, y, fs, lags=3, slow_decimate=4,
slow_lags=16)` returns both results and both models, and
`decimated(time, u, y, 4)` is the record the second belongs to.

With a measured input the second model is given the input a few decimated
samples ahead (`slow_lead`, half its lags unless set). Samples that have been
low-pass filtered and thinned are related differently from the original ones:
the response at one sample depends on the input a few samples either side of
it. A model allowed only past input makes up for that with a pole outside the
unit circle, and its free run diverges; this happens on a simulated linear
system with random or pulse input as much as on test data. With the lead, the
second model's free run of a whole dumbbell ringdown, driven by the measured
hammer force, has error 0.09 to 0.33 for the linear part. A second model with
few lags (8 or fewer) and an input can still be unstable; the free-run error
on its page shows it. Responses-only fits are not affected.

On a simulated two-mass ringdown with a cubic spring (8 s at 1000 Hz), one
free run over the whole record has error 0.09 for the single linear model and
0.02 for the network, with the input or without it, and the second mode's
local frequency falls 0.8 Hz as the response decays. At three times that
impact the responses-only run diverges: with no input to correct it, a model
that is slightly unstable has nothing to hold it over thousands of samples.
Tested on simulations only, not yet on a measured impact.

### A scale-free network, for accuracy at low level

The plain network is exact only where the record is loud: it sees its
inputs on one fixed scale and its errors count in absolute terms.
`NarxModel.fit(..., scale_free=0.02)` divides what the network sees by
its own rms size s (0.02 is the floor of s, in rms units of the record),
gives the network that shape and log s, and multiplies its output by s.
`level_input=False` leaves log s out; the network's part then behaves the
same at every level by construction, which is right for a joint that is
only softer one way than the other and wrong for a gap or a cubic spring.
On a simulated chain with such a joint the model run alone went from 31 to
43% error at low level to 4%. Both options are off by default and are not
yet in the GUI. See `experiments/waveform`.

### Reading a pole from the network: tangent or secant

`local_modes(..., average=W)` averages the network's slopes over W samples
(the tangent model). That weighs every instant of the cycle alike, and it is
not the frequency the response oscillates at: on a simulated ringdown with a
softening cubic spring it overstates the shift in frequency with amplitude
about twofold (true 96.6 Hz at the highest amplitude, tangent 95.6). On the
dumbbell rocking mode it was about 1 Hz from the measured frequency, with
damping scattered about zero.

`local_modes(..., average=W, method='secant')` fits a linear model by least
squares to the network's own predictions over the W samples
(`secant_slopes`). It weighs each instant by the size of the motion, as a
linear fit to the measured window does, and its pole is the frequency of the
oscillation (96.5 Hz in the same simulation; 0.15 Hz rms from sliding-window
fits on the dumbbell rocking mode, with the right trend). Use the secant
model beside a measured frequency or a linear fit; use the tangent model,
without averaging, for how the stiffness changes within a cycle.

The network fit behind the GUI's NN pages (`fit_and_linearise`) now reads its
local models by secant fit (`reading='secant'`, the default; "local model
read as" in the Fit Network dialog). `reading='tangent'` gives the averaged
slopes used before. A span shorter than three times the number of
coefficients falls back to the tangent, and the page says which was used.

`NarxModel.fit(..., weight='level')` counts each error as a share of the
local rms level, for the linear part, the network and the tuning. Without it
a decay is fitted mostly where it is loud. It steadied the damping of the
dumbbell rocking mode; on the cubic simulation it made the frequency
slightly worse (0.19 against 0.10 Hz rms), so it is an option, not the
default. With it, a mode that has died away into the noise is no longer
reported for the rest of the record.

Load order: PyTorch and scikit-learn each bring an OpenMP library, and the
process aborts in scikit-learn's clustering if PyTorch was loaded first.
`cva_nn` loads scikit-learn first; do the same in any script that imports
`torch` directly.

## Replicating the response to a new input with a network

Can a network trained on random-excitation records at several levels
reproduce the acceleration response to a new random input?
`run_nn_replicate.py` tests it on six systems, and `cva_replicate.py`
holds the pieces for your own records:

```python
from cva_replicate import fit_levels, free_run_record, compare
m = fit_levels([(u1, y1), (u2, y2), (u3, y3)], fs, lags=8, hidden=128)
p = free_run_record(m, u_new, y_new)       # simulation, not one step ahead
c = compare(y_new, p, fs, skip=m.reach)     # c.nrmse, c.psd_db, c.rms_ratio ...
```

`fit_levels` stacks the records and gives zero weight to the rows that
reach back across a join. `free_run_record` starts from the first few
measured samples and then sees only the measured input and its own
predictions: the honest test, since a one-step prediction always looks
good and hides drift.

```bash
python run_nn_replicate.py                 # all cases (about 15 min), then plots
python run_nn_replicate.py chain chaotic   # some cases; each saves its own .npz
python run_nn_replicate.py plot            # plots and tables from saved cases
```

Results (1% measurement noise on every record, so 1-2% is the floor;
figures in `docs/images/nn_replicate/`):

| system | trained at | test | free-run nrmse | PSD error |
|---|---|---|---|---|
| six-mass linear chain | levels 1, 3, 10 | level 2 / 5 | 1.6% / 2.0% | 0.0 dB |
| r6dof linear records | first 40 s, 1x and 5x | last 20 s of each | 0.1% / 0.0% | 0.0 dB |
| hardening Duffing | force rms 0.2, 0.5, 1.0 | 0.35 / 0.75 | 2.9% / 4.4% | 0.1 dB |
| hardening Duffing | same | 1.5 (above the range) | 22% | 0.9 dB |
| double well, one well | 0.03, 0.05, 0.07 | 0.06 | 8.8% | 0.2 dB |
| double well, chaotic (λ>0) | 0.3, 0.6, 1.0 | 0.8 | 116% (waveform lost) | 1.6 dB |

For the nonlinear systems the linear model of the same form gives 59-102%
error, so the network is doing the work. In the chaotic case no model can
follow the waveform: the true system run again from a state 1e-4 away does
no better (130%). What matches there is the statistics: rms ratio 0.92,
kurtosis 11.1 against 10.7, PSD within 1.6 dB (the true re-run: 2.2 dB).
Use the chaos test (`cva_chaos`) to choose the target: a waveform match
when λ < 0, a statistical match when λ > 0. Above the highest trained
level the error grows quickly, so train up to the level you need.

The Duffing records are decimated to 5 Hz, about 30 samples per natural
period (see the chaos section on why). The network for them is larger
(`lags=12, hidden=256`) than for the linear chain; with `hidden=64` the
in-range errors were 5-25%.

## Solving for the drive that gives a target response

The inverse problem: given a target acceleration waveform, find the drive
that produces it. This is drive-file estimation, as in time waveform
replication (TWR), with the network in place of the FRF. `cva_inverse.py`
holds the tools and `run_nn_inverse.py` tests them against the true system.

```python
from cva_replicate import fit_levels
from cva_inverse import narx_frf, frf_drive, solve_drive, twr_iterate, network_iterate
net = fit_levels(records, fs, lags=12, hidden=256)       # as above
lin = fit_levels(records, fs, lags=12, hidden=0)         # its linear part
H = lambda f: narx_frf(lin, f)                           # parametric FRF
u0 = frf_drive(H, None, fs, target, band=band)           # linear inverse
sol = solve_drive(net, target, u_init=u0, band=band, fs=fs,
                  u_limit=peak_trained_force, optimizer='lbfgs')
# then on the real system: run sol.u, and if needed correct it
h = network_iterate(run_system, net, target, sol.u, runs=2, band=band, fs=fs)
```

`solve_drive` cuts the record into overlapping windows, starts each from
the target's own history, runs the network on its own predictions and
adjusts the drive by L-BFGS until the run follows the target. The drive is
kept inside the trained band, its size lightly penalised (which keeps it
finite at antiresonances), and it can be force-limited with a smooth
saturation at the largest trained input, so the network is not asked
about levels it has not seen. `twr_iterate` is classic TWR on a system you
can run (drive, measure, correct with the inverse FRF); `network_iterate`
is the same loop with the network solving each correction.

```bash
python run_nn_inverse.py                 # chain, hardening, r6dof, then plots
python run_nn_inverse.py chain           # one case
python run_nn_inverse.py plot            # plots and tables from saved cases
```

Every target is the true system's response to a hidden drive at a level
the network was not trained at, so an exact answer exists. Results (response error
measured on the true system run with the solved drive; figures in
`docs/images/nn_inverse/`):

| system | trained at | target | FRF inverse | network drive | + network corrections (2 runs) |
|---|---|---|---|---|---|
| six-mass linear chain | levels 1, 3, 10 | level 5 | 0.70% | 0.45% | 0.10% |
| hardening Duffing | force rms 0.2, 0.5, 1.0 | 0.5 | 150% | 2.7% | 0.40% |
| hardening Duffing | same | 0.75 | 190% | 12.8% | 7.3% |
| r6dof linear (measured) | first 40 s, 1x and 5x | last 20 s, 5x | - | 0.5% (network run) | - |

On the linear chain the FRF inverse is already good and the network
matches it; classic TWR from either start converges. On the hardening
Duffing the linear inverse is useless (150-190%), and TWR with a linear FRF
correction diverges even when started from the network's drive, since the
FRF is wrong by more than the error being corrected. The network drive is
within 3-13% on the first run, and with the network also solving the
corrections the error falls on each run. There is no simulator for r6dof,
so its check is the solved drive against the measured drive that made the
target: 0.2% in the band where the system responds.

The drive is only determined where it moves the response. Below the first
Duffing mode and above the last chain mode, a different drive gives nearly
the same acceleration, so the solved drive differs from the hidden one
there (16-32% overall) while matching it in the response band. On a
hardening system that slow part still matters a little, through the
displacement it causes, which the network cannot see from 2.4 s of
acceleration: that is the main limit at 0.75. The Duffing solve takes
about 3 minutes on one thread; use `optimizer='lbfgs'` (Adam crawled on
these problems). A chaotic system has no waveform answer over long
records: match the PSD and statistics instead.


## Level ramps and more controls than drives

Two problems of multi-shaker control that a low-level model does not
solve on its own, prototyped in `cva_ramp.py` and `run_level_ramp.py` on
a simulated article with two drives, four accelerations and a hardening
joint (`cva_sim.MimoChain`; at -12 dB the joint barely acts, at 0 dB the
response is 40% off linear).

**The level ramp.** System identification is a random run at -12 dB; the
test then steps to 0 dB in 3 dB steps, so the higher levels are not in the
training data. `update_network(model, records)` fine-tunes the network on
every run's data as the test goes, keeping the FRF from identification as
its linear part (a hybrid: FRF plus a network that learns only what the
FRF misses). Each level's first drive is solved through the network from
the last level's drive carried up 3 dB, allowing for the network's error
on the last run; corrections are solved through the network for the
target less what the network got wrong on the run.

```python
from cva_ramp import update_network
data = [sysid]
for level in levels:
    ...                                   # run, measure y
    data.append((u, y))
    update_network(net, data)             # FRF part kept, network fine-tuned
```

Response error (2 controls at the drive points), first run at each level
and after 4 corrections:

| level | FRF + TWR | network trained at -12 dB only | network updated as it ramps |
|---|---|---|---|
| -12 dB | 1.7% -> 0.7% | 2.4% -> 2.5% | 2.4% -> 2.5% |
| -6 dB | 8.2% -> 0.7% | 12.6% -> 2.3% | 6.5% -> 2.2% |
| -3 dB | 19.3% -> 1.2% | 42.3% -> 14.4% | 13.2% -> 1.7% |
| 0 dB | 38.6% -> 88.5% (diverges) | 84.4% -> diverges | 18.7% -> 1.2% |

Near linear, FRF + TWR is the more precise (the network corrections level
off near 2%). At 0 dB the FRF correction is too wrong to converge, and a
network that never saw the higher levels is worse than the FRF (first-run
peak 1.67x the target's: an overtest). Learning as the test ramps is what
makes the network useful: the first run at 0 dB peaks at 1.10x the target
against 1.23x for FRF + TWR, and four runs bring it to 1.2%. The warning
before a step is the network's own error on the last run (its free run
against the measurement): it grows by a steady factor per 3 dB and tracks
the control error. Several networks trained alike were tried as a warning
too and did not work: they all start from the FRF and extrapolate the same
way, so they agree while all wrong.

**More controls than drives.** The target is then out of reach in
general, and the drive is a weighted best fit.

* `reachable_waveform(H, fs, target, weights)`: the part of a waveform the
  drives can produce (linear model), so the shortfall is seen before the
  test.
* Random: `asd_drive(Hf, asd, weights)` fits the control ASDs alone, the
  cross terms left free, error in dB, controls weighted; `cpsd_drive` is
  the pseudo-inverse of the full CPSD for comparison; `realize` makes the
  drive. For four uncorrelated flat ASDs from two drives, the full-CPSD
  pseudo-inverse misses by 2.7-5.7 dB rms (49% of lines within 3 dB); the
  ASD fit by 1.9 dB (87%); weighting controls 1 and 3 by 3:1 puts them at
  0.5-0.8 dB on the nonlinear system, paid for by controls 2 and 4.
* Transient: `solve_drive(..., weights=, time_weights=)` weights controls
  and stretches of time (main pulse over ringing), and
  `bestfit_iterate` corrects on the real system by what the model got
  wrong (measured less predicted), not by the tracking error, which holds
  the unreachable part and would push the drive up run after run. A field
  burst made with a third force where the lab has no shaker, replicated
  with two drives at 0 dB (error over the main pulse, priority controls
  1 and 3):

| drive | c1 | c3 |
|---|---|---|
| linear reachable part (prediction) | 14% | 10% |
| FRF pseudo-inverse, equal / channel weights | 45% / 43% | 42% / 51% |
| linear model, channel and time weights | 43% | 51% |
| network, channel and time weights | 21% | 22% |
| network, after one correction | 20% | 17% |

The network solve is force-limited to the largest trained drive
(`u_limit`); without it the network bought a slightly better fit with
drives three times the size the field event needed.

**Random through the network, ASDs only.** `network_asd_drive(model, fs,
asd_fn, Suu0, f0)` sets the drive CPSD (Suu = L L^H per line, cross terms
free) so that the ASDs the FRF + network model predicts match the target:
each iteration draws fresh random frames of drive from Suu, runs the model
on them from rest, and reduces the dB error of the predicted ASDs by Adam
on L. The drive is capped at the rms the model was trained to
(`u_rms_limit`) and kept to the test band. `network_asd` gives the
predicted ASDs for a drive CPSD, for the closed-loop correction (target
times predicted over measured). `buzz_cpsd` builds the full target CPSD
Rattlesnake's buzz method uses (spec ASDs, coherence and phase from flat
random), for comparison. Three starts for the cross terms, results in
the tables (`python run_level_ramp.py netrandom`, about 7 minutes).


```bash
python run_level_ramp.py                 # ramp, bestfit, then plots (about 25 min)
python run_level_ramp.py ramp            # one study
python run_level_ramp.py plot            # plots and tables from saved runs
```

Figures and tables in `docs/images/level_ramp/`.


## Neural network random control in Rattlesnake

`rattlesnake_nn_random.py` is a random control law for Rattlesnake
(Sandia's open-source vibration controller) that solves the drive through
the FRF + network hybrid above. In Rattlesnake set the Control Python
Script to this file, the function to `NetworkRandomControl`, and the
function type to Class. The law itself is `cva_rattlesnake.HybridRandomControl`.

Rattlesnake hands a random control law spectra only (the specification,
the FRF, and the last response and drive CPSDs), all normalised to 0 dB.
A network needs time data and the true level, so the law also reads
Rattlesnake's time-data stream (the netCDF4 file it writes with streaming
on). From the stream it takes the identification record (to train the
hybrid if no trained model is given), a record at each test level (to
update the network as the level rises, the FRF part kept), and the true
level (streamed drive power over the normalised drive CPSD's power).

Each step, once a full fresh average is in:

1. the hybrid predicts the response ASDs for the drive just applied; the
   correction is its mismatch with the measured ASDs (model error, not
   tracking error, so the unreachable part is not chased);
2. the drive CPSD is solved through the network for the target times the
   relaxed mismatch, cross terms free (`network_asd_drive`), capped at the
   drive rms the network was trained on;
3. at every new level the network's free-run error on the new data is
   logged before it learns it (the warning); if it cannot fit the level
   after learning either, the law falls back to the FRF law (linear ASD
   fit with the same mismatch correction; `mode = frf` runs it throughout).

The slow work runs on a worker thread, so Rattlesnake keeps running on the
last drive while the next is solved.

Extra parameters (one per line), for example:

```
stream = /Users/me/tests/run1_stream.nc
control_rows = 0,1,2,3
drive_rows = 4,5
decimate = 4
log = /Users/me/tests/run1_nn_law.log
```

`run_rattlesnake_nn.py` tests the law offline in a loop that calls it the
way Rattlesnake's random environment does (the file loaded by importlib,
Rattlesnake's arguments and order, level-normalised CPSDs, one call per
new frame, a stream file in Rattlesnake's layout), on the simulated
article of the ramp study, over a -12 to 0 dB ramp with 4 drive updates
per level. Target flat ASD 2-16 Hz, 32 averages of 512-sample frames
(the ASD estimate alone scatters about 0.8 dB rms). Mean rms dB error,
first drive at the level -> after 4 updates (worst line on the first):

| set-up | level | Rattlesnake pinv | FRF law | network law |
|---|---|---|---|---|
| 2 controls, strong joint | -3 dB | 1.31 -> 1.23 (+6.4) | 1.05 -> 1.01 (+4.2) | 0.98 -> 0.97 (+2.5) |
| | 0 dB | 1.65 -> 1.70 (+6.4) | 1.22 -> 0.95 (+6.0) | 0.94 -> 0.88 (+3.1) |
| 4 controls | 0 dB | 4.33 -> 4.17 | 2.18 -> 2.13 | 2.14 -> 2.17 |

The joint of the ramp study hardly acts under a flat acceleration spec
(the drive avoids the modes: 1% of its linear force at 0 dB), so the
"strong" set-up makes its cubic term 34x stiffer (35% at 0 dB) and
identifies at -24 dB. There the network law's first drive at each new
level is the better one (worst line +2.5 to +3.1 dB against +4.2 to +6.0
for the FRF law), and after corrections both sit near the estimation
floor. The network law also reached the same ASDs with about 40% less
drive rms (0.52 against 0.86 at 0 dB). With 4 controls and 2 drives all
laws hit the reachability floor of about 2.1 dB. Not yet tried inside
Rattlesnake itself: reading the stream while Rattlesnake writes it is the
main thing to check there, with Rattlesnake's simulated hardware first.

```bash
python run_rattlesnake_nn.py                 # 4 and 2 controls (about 45 min)
python run_rattlesnake_nn.py strong          # the strong joint (about 20 min)
python run_rattlesnake_nn.py plot            # plots and tables from saved runs
```

Figures and tables in `docs/images/rattlesnake_nn/`.


## A ladder of models, and the poles they agree on

A model with a few lags resolves only the modes with a moderate number of
samples in each cycle, so no one sample rate and lag count suits a record
with a slow mode beside a fast one. `cva_ladder.py` fits the record at the
full rate and at each halving of it (the rungs), with the same few lags, and
from each rung keeps only the poles with 5 to 20 samples per cycle. The
bands of neighbouring rungs overlap, and each rung is fitted with more than
one lag count (3 and 4 unless set), so a mode is seen by several runs.

```python
from cva_ladder import ladder, consensus, tracks, plot_ladder
lad = ladder(u, y, fs)          # u = None for responses only
con = consensus(lad)            # poles the runs agree on, at each time
trk = tracks(con)               # the same, grouped along time into modes
plot_ladder(lad, con, trk, 'ID1-LC1').savefig('ladder.png')
```

At each time the poles of all the runs are grouped by frequency (within 3%)
and shape (MAC 0.7 or more). A group is kept if at least two runs, and at
least half of the runs whose band holds that frequency, are in it; the range
of the group is a first measure of how well the pole is known. This is the
stabilisation diagram of modal analysis, across sample rates as well as
model orders, and along time. The figure shows the ladder itself (every
run's poles and its band), the agreed frequencies and damping against time,
and the mode shapes.

Each run is a linear model fitted to a sliding window (240 samples at every
rung, so a slow rung's window is long in time); the whole ladder takes about
a second. `network=True` fits the network once at each rung instead, with
errors weighed by level, and reads its secant model over the same window
(see "Reading a pole from the network" above); on the dumbbell records it
then finds the same modes as the linear ladder (about 70 s for ten runs). With a measured input the decimated
rungs see it half their lags ahead, as the second model of a pair does.

On the dumbbell ringdowns at 20 kHz (four accelerometers, responses only,
1.6 s) the ladder finds the rocking mode and the axial mode without any
setting chosen for the record: 145.2 and 1390 Hz on the solid specimen,
98.4 and 1209 Hz on ID1-LC1, 111.0 and 1157 Hz on ID9-LC1.

In the GUI: load a record and press "Ladder of Models …" (also in the Run
menu). The dialog takes the lag counts, the window, the samples per cycle
kept, how close two poles must be to count as one, whether the models are of
the responses alone (fitted from after the excitation stops), and whether the
network is fitted at each rate; it shows the rates that will be used and the
range of frequencies they cover. The fit runs in a separate process and can
be stopped. The result is a page named Ladder, and the modes found are
listed in the log pane.

A second page, "Ladder: amplitude" (`cva_coupling.py`), shows two signs of
a nonlinear structure for the modes the ladder agreed on:

- **Frequency against amplitude.** Each mode's frequency against its own
  amplitude, as a change in % from its value at low amplitude; a curve that
  falls to the right is softening. The frequency is taken from the record
  (the responses projected on the mode's shape, filtered to a band about the
  mode, and the rate of change of phase averaged over several cycles); the
  ladder's own values are drawn as crosses, with its damping below. The log
  gives the change between the loudest and the quietest quarter of the
  times and the rank correlation of frequency with amplitude.
- **Coupling.** Whether a fast mode's frequency follows a slow mode's
  motion within each slow cycle, as when rocking opens and closes a joint
  that the fast mode works. The ladder's window is longer than a slow cycle
  and averages this away, so the fast mode's frequency is taken moment by
  moment from the record. A grid gives the correlation for every fast and
  slow pair (the fast at least 2.5 times the slow); for the strongest pair
  the page shows the fast frequency against the slow motion, with the slope
  in Hz per unit, and a stretch of both along time. A pair is marked coupled
  when the correlation is 0.5 or more and the swing at least 0.05% of the
  fast frequency. The fit allows any phase between the two.

That is how a free decay is read. In a record driven throughout (random
vibration) the response at any moment is mostly forced, and a mode's
frequency cannot be read from the phase of its signal. The page then uses
fitted models instead: the record is taken at the sample rate where the
mode has 8 to 16 samples a cycle, its samples are sorted by the mode's
amplitude at the time into eight bins of equal count, and a linear model
(4 lags, with the input if it was measured) is fitted to each bin; its pole
is the mode's frequency and damping at that amplitude. Error bars come from
leaving out a fifth of each bin in turn. The log gives the change in
frequency and in damping for each doubling of amplitude. For coupling the
samples are sorted by the slow mode's signal instead and the fast mode's
frequency is read in each bin; a line and a parabola are fitted, since the
frequency may follow the slow motion itself (a joint that opens one way) or
only its size (a cubic spring). A pair is marked coupled when a coefficient
is 4 standard errors or more and the swing at least 0.05% of the fast
frequency. The bottom panel shows each mode's amplitude along the record.
The method is chosen by the record: responses alone that die away are read
as a decay, anything else as driven (`method=` to choose).

On the six-mass simulations (2500 Hz, 60 s, measured base input) the linear
record shows no trend in any mode and no coupled pair; `r6dofcubic2out`
shows every mode hardening (0.3 to 1.7% per doubling of amplitude) and the
175 and 267 Hz modes following the size of the 59 Hz mode's motion.

```python
from cva_coupling import amplitude_and_coupling, plot_amplitude, describe_amplitude
res = amplitude_and_coupling(time, y, fs, lad, trk, u=u)   # u=None if not measured
plot_amplitude(res, 'ID1-LC1').savefig('amplitude.png')
print('\n'.join(describe_amplitude(res)))
```

On the dumbbell records (eight accelerometers, responses only) the axial
mode follows the rocking mode with a swing of 60 Hz on ID1-LC1, 50 Hz on
ID4-LC1, 24 Hz on ID1-LC5 and 1.7 Hz on ID9-LC1, in step with the rocking
acceleration, and no pair is marked on the solid specimen. A heavily damped
or weak mode is not read. The amplitude is that of the mode's signal, the
responses projected on its shape at unit length, so it is not one
accelerometer's reading.

Limits: the record must hold four windows at a rung for that rung to be
used, so the slowest mode found is set by the record length; a mode in the
band of a single rung is agreed only between lag counts; and a harmonic of a
strong mode is reported as a mode (198 Hz on ID1-LC1).

## Plotting

Every plot method builds a figure, optionally saves it, and **returns the
`Figure`**. `plot_per_cluster` returns a list, one figure per cluster.

`CVARun.plot_time_history()` and `CVARun.plot_spectral_density()` need the
record only — no CVA results — so it can be judged before the sweep.

`plot_time_history()` draws one excitation channel and the first few responses
(`max_out`, default 3) rather than all of them, and shades the proposed window.
Long traces are drawn as min/max bands with the block mean through them, so the
single-sample peak of an impact still shows instead of being strided over. In
the GUI, dragging across any of its panels sets the window.

`plot_spectral_density()` needs the record only too, so
a record can be judged before the sweep. Three stacked panels: excitation PSD,
response PSD with all channels overlaid, and response PSD per channel as a map.
Welch segment length (`nperseg=0` picks it from the record) and the plotted
`f_max` are exposed in the GUI's Plots group.

Script use pops a window as before. A GUI embeds the returned figure instead and
must first suppress the blocking show:

```python
import cva_plotting
cva_plotting.set_show(False)
```

## Parallelism

`CVARun.run(n_jobs=-1)` evaluates windows with joblib threads. Window 0 runs
serially first to fix the model rank, which is then passed explicitly to every
worker — so the parallel path is deterministic and produces results identical to
the serial path (verified: equal ranks, `max |Δeigenvalue| = 0.0`), at roughly
2× speedup on this hardware.

`run(progress_cb=...)` reports `(done, total, elapsed, eta)` roughly 100 times
per sweep on both paths; the GUI uses it to drive the progress bar, and scripts
can ignore it and read the printed percentages instead. `run(stop_cb=...)` is
polled once per window and raises `InterruptedError` when it returns True.

**Do not emit a Qt signal from `progress_cb`, `stop_cb`, or anything else the
parallel path calls.** Those run on joblib worker threads, which Qt did not
create; emitting from them hangs the event loop, and the updates arrive in one
batch after the sweep finishes — if they arrive at all. The GUI's workers write
their progress and log lines into plain attributes and a `deque`, and a
`QTimer` on the GUI thread moves them onto the screen.

## Repository notes

`cva_run_preparallel.py`, `cva_runs_pre_pred_err.py` and
`run_cva_pipeline (from backup).py` are superseded snapshots kept for reference.
They have drifted from the live modules and are not importable as a set — do not
develop against them.
