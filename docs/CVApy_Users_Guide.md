---
title: "CVApy User's Guide"
subtitle: "Installing and using CVApy and its GUI on Windows and on a Mac"
date: "3 December 2026"
---

# What CVApy does

CVApy looks for nonlinear behaviour in vibration records. It fits local linear models along a record, follows the modes of those models, and shows how frequency, damping and mode shape change with time and with amplitude. It runs from a window (the GUI) or from Python scripts. This guide covers the GUI; `README.md` in the repository describes the methods and the scripts.

**On Windows, follow `docs/INSTALL_WINDOWS.md`** instead of the installation steps below. It goes step by step from a bare computer, covers running CVApy from Spyder, and has a longer troubleshooting table. The steps below are the short version.

# Installing

The steps are the same on Windows and on a Mac except where noted. Allow about 4 GB of disk space and 20 minutes.

## 1. Install Miniconda

Download Miniforge for your computer from <https://conda-forge.org/download/> and accept the defaults. (Miniconda or Anaconda also work; the command in step 3 keeps them to the free conda-forge channel.)

- **Windows:** afterwards, open **Miniforge Prompt** (or Anaconda Prompt) from the Start menu. All commands below are typed there.
- **Mac:** open **Terminal**. Pick the Apple silicon installer for an M-series Mac, the Intel one otherwise.

## 2. Get the code

With Git installed (<https://git-scm.com>):

```
git clone https://github.com/githunter333/CVApy.git
cd CVApy
```

If GitHub asks you to sign in, you need to be given access to the repository first. Without Git, use the green **Code** button on the GitHub page, choose **Download ZIP**, unpack it, and `cd` to the unpacked folder.

## 3. Create the Python environment

One line; it takes several minutes:

```
conda create -y -n cvapy --override-channels -c conda-forge python=3.13 numpy scipy scikit-learn h5py matplotlib joblib pyside6 pytorch pytest spyder-kernels=3.1
```

On Windows write `"pytorch=*=cpu*"` (with the quotes) in place of `pytorch`, which avoids several gigabytes of graphics-card libraries CVApy does not use. `spyder-kernels` is needed only to run CVApy from Spyder. PyTorch is used only by the network fits and may be left off the line. Do not add it later with `pip install torch`; use `conda install -n cvapy -c conda-forge pytorch`.

## 4. Check the installation

```
conda activate cvapy
python check_install.py
```

The last line should read `All checks passed`. For the full test suite, `python -m pytest tests -q`: after a minute or two the last line should read `94 passed` or more (the count grows as tests are added).

## 5. Start the GUI

```
conda activate cvapy
python cva_gui.py
```

Type these in the CVApy folder each time. On Windows, a file `cvapy.bat` on the desktop saves the typing (change the two paths to suit your computer):

```
call "%USERPROFILE%\miniforge3\Scripts\activate.bat" cvapy
cd /d "%USERPROFILE%\CVApy"
python cva_gui.py
```

## Updating

In the CVApy folder: `git pull`. Then close and restart the GUI.

# A first run with the sample record

The repository includes a short record, `bltimedatashort.txt` (3001 samples at 3200 Hz, one input, 17 responses).

1. Press **Browse …** and choose `bltimedatashort.txt`.
2. The Record panel fills in. Column 0 is recognised as time, column 1 is set to Excitation and the others to Response. Two pages appear: **Time history** and **Spectral density**.
3. Press **Ladder of Models …** and then **Run**. Two more pages appear after a few seconds: **Ladder** and **Ladder: amplitude**. The modes found are listed in the log pane below the plots.

![The GUI with the sample record loaded. Left: the settings panel and the buttons. Right: the pages, with the log below.](images/guide_loaded.png){width=6.5in}

# The window

- **Left:** settings in groups (Record, Analysis window, Output, CVA, Clustering, Mode shapes, Stages, Nonlinearity analysis, Plots). Scroll for the lower groups. The eight buttons are below.
- **Right, top:** the pages, one tab each.
- **Right, bottom:** the log. Every table of results is written here and can be copied.
- **Bottom edge:** status line and progress bar.

# Loading a record

| Kind of file | What to do |
|---|---|
| Text file with a time column (`.txt`, `.dat`, `.csv`) | Nothing; the sample rate is taken from the time column |
| Text file with no time column | Type the sample rate in **fs** and press Enter |
| A pair, `<name>in.dat` and `<name>out.dat` | Choose either; the other is found and shown in **Paired with** |
| MATLAB `.mat` (not saved as version 7.3) | The largest matrix in the file is used, one column per channel; type the sample rate |
| UFF or UNV (`.uff`, `.unv`, or no extension) | Nothing; the time histories (dataset 58) are read with their rate, channel names and units, and force channels are set to Excitation. Spectra and frequency responses in the file are skipped |

- Each column has a **Role**: Time, Excitation, Response or Ignore. Check these before going on; set each measured input to Excitation.
- If all channels are in one file but a partner file was found by name, clear **Paired with**.
- When the force and a response are in two files (as some UFF exports are written), open the force file and choose the response file under **Paired with** with the **…** button.
- **decimate** lowers the sample rate before anything else is done.
- A `.mat` file holding inputs and responses in separate matrices must first be written as one matrix. See *Running the nonlinearity analyses on your own data* in `README.md`.

## The analysis window

Drag across any panel of the Time history page to choose the stretch of the record to analyse, or type **t start** and **t end**. **Suggest** picks one to suit the record; **Full record** clears it. **Sweep size** shows how many samples and windows the choice gives, and warns when a run would take hours.

# The analyses

Each button adds pages to the right. A record must be loaded first, except for the spectra file.

| Button | What it does | Pages it adds |
|---|---|---|
| **Load record** | Reads the record again with the current settings | Time history, Spectral density |
| **Ladder of Models …** | Fits simple models at the full sample rate and at each halving of it, and keeps the modes that several fits agree on. No lag count or rate to choose | Ladder; Ladder: amplitude |
| **Analyse Nonlinearity** | Coherent and non-coherent response, residual, behaviour against level, energy outside the excitation band, coupling, regimes. Needs an Excitation channel | Nonlinearity, Residual, Level, Coupling, Regimes and others |
| **Run Pipeline** | The full sliding-window CVA sweep, clustering of the modes and mode shapes. The slowest of the analyses | Sweep, cluster and mode pages |
| **Fit Network …** | Fits a neural network to the record and reads local models from it. Needs PyTorch | Pages marked "NN" |
| **Analyse Spectra File …** | Works from stored spectra (`.mat` or `.npz`) in place of time histories | Spectra file |
| **Regenerate Plots** | Redraws the pages after a change in the Plots group, without running again | |
| **Stop** | Stops the run in progress; partial results are dropped | |

For most records the ladder is the place to start: it is quick and has no settings that depend on the record.

## The ladder dialog

![The ladder dialog. The line at the bottom gives the sample rates that will be used and the range of frequencies they cover.](images/guide_ladder_dialog.png){width=3.8in}

- Leave the settings as they are for a first run.
- Tick **responses only** for a free decay (a hammer hit, a ringdown) or when no input was measured. Leave it unticked for a record driven throughout with a measured input.
- A mode slower than the range shown needs a longer window.

## Reading the Ladder page

![The Ladder page for a random vibration test. Left: every fit. Middle: the modes the fits agree on, along time, and their damping. Right: mode shapes.](images/guide_ladder.png){width=6.5in}

The log lists each mode: its frequency (with its value at the start and end of the record), damping, how many of the times it was found at, and how many fits agreed.

## Reading the Ladder: amplitude page

![The Ladder: amplitude page for a random vibration test.](images/guide_amplitude.png){width=6.5in}

- **Top left:** each mode's frequency against its own amplitude, as a change in percent. A curve falling to the right is softening; rising is hardening.
- **Bottom left:** damping against amplitude.
- **Top middle:** a grid of fast and slow pairs of modes. A boxed cell marks a fast mode whose frequency follows a slow mode's motion (modal coupling).
- **Top right:** the surest pair in detail: the fast mode's frequency against the slow mode's signal at the same moment. A sloped line or a clear parabola through the points is coupling.
- **Second line of the title:** names the coupled pairs, or says that none was found.
- The log says in words which modes soften or harden and which pairs are coupled. "Not read" means the mode was too weak or too heavily damped to judge.

The page chooses its method from the record: a free decay is read from the phase of each mode's signal, a driven record from models fitted at each level of amplitude.

# Zooming and saving

- **Mouse wheel:** zooms the panel under the cursor, about the cursor. Hold `x` or `y` to zoom one direction only. On a page tall enough to scroll, the wheel scrolls and Ctrl+wheel zooms.
- **Double-click a panel:** opens a copy of it alone in its own window, which can be resized.
- **Toolbar above each page:** home (restore), back, forward, pan, zoom box, save this page.
- **File ▸ Save All Figures:** writes every page as a PNG to a folder you choose.
- **Results root** (Output group): where Run Pipeline writes its files. On a new computer it starts as a folder `CVA_Results` in your home folder.

# If something goes wrong

| What you see | What to do |
|---|---|
| `conda` is not recognised (Windows) | Use Miniforge Prompt (or Anaconda Prompt), not the ordinary Command Prompt |
| `CondaToSNonInteractiveError` | Add `--override-channels -c conda-forge` as in step 3 |
| Spyder: CVApy modules or PySide6 not found | Spyder's interpreter is not the `cvapy` environment: Tools ▸ Preferences ▸ Python interpreter ▸ Selected interpreter, then restart the console |
| `No module named PySide6` or similar | The environment is not active: `conda activate cvapy` |
| `import torch` stops Python | PyTorch was installed with pip. Remove the environment (`conda env remove -n cvapy`) and create it again with the line in step 3 |
| The record loads but no plots appear | The file has no time column: type the sample rate in **fs** and press Enter |
| Every frequency is wrong by the same factor | The sample rate is wrong |
| Fit Network … reports that PyTorch is missing | `conda install -n cvapy -c conda-forge pytorch` |
| The window stops responding | Press **Stop** and wait. If that fails, on a Mac type `pkill -f cva_gui.py` in Terminal; on Windows close the Miniforge Prompt window or end `python.exe` in Task Manager |
| A `.mat` file is refused as version 7.3 | In MATLAB, save it again with `save(..., '-v7')` |

The scripts named `run_blockhead.py`, `run_bridge.py` and `run_r6dof_*.py` point at data folders on the author's computer. To use them elsewhere, change the path near the top of each.

When reporting a problem, copy the text of the log pane and of the Miniforge Prompt (Anaconda Prompt) or Terminal window.
