# Installing and running CVApy on Windows

A step-by-step guide for a Windows 10 or 11 computer that has nothing on it
yet. Each step says what you should see, so that you can tell it worked
before going on. Allow about 30 minutes and 4 GB of disk space.

What you end up with:

- **Miniforge**, which manages Python and its packages.
- A Python **environment** called `cvapy`: a folder holding one Python and
  the packages CVApy needs, kept apart from any other Python on the computer.
- The **CVApy folder**, with the code and a sample record.
- Optionally **Spyder**, set up to run CVApy.

> **About environments.** Every program that runs Python code (the command
> prompt, Spyder, anything else) uses whichever environment it is pointed at.
> CVApy works only in the `cvapy` environment. Nearly every "it worked
> yesterday" or "module not found" problem comes from running in another
> one. Section 8 shows how to check.

## 1. Install Git

Download Git for Windows from <https://git-scm.com/download/win> and run the
installer, accepting every default.

*Without Git:* on the CVApy GitHub page use the green **Code** button,
**Download ZIP**, and unpack it to `C:\Users\<you>\CVApy`. Skip step 3. You
will not be able to update with `git pull`; download the ZIP again instead.

## 2. Install Miniforge

Download **Miniforge3-Windows-x86_64.exe** from
<https://conda-forge.org/download/> and run it.

- Choose **Just Me**.
- Keep the suggested folder, `C:\Users\<you>\miniforge3`. If your user name
  has spaces or accents, use `C:\miniforge3` instead.
- Leave the other boxes as they are.

Then open **Miniforge Prompt** from the Start menu. **Every command in this
guide is typed in Miniforge Prompt**, not in the ordinary Command Prompt or
PowerShell. The prompt starts with `(base)`.

*Why Miniforge and not Anaconda or Miniconda:* Miniforge takes packages
from conda-forge only. Anaconda and Miniconda also use Anaconda's own
channel, which now stops with a Terms of Service question
(`CondaToSNonInteractiveError`), and which needs a paid licence in larger
organisations. **If Anaconda or Miniconda is already installed**, you can use
it instead: open **Anaconda Prompt** where this guide says Miniforge Prompt.
The `--override-channels` in step 4 keeps it to conda-forge.

## 3. Get the code

```
cd %USERPROFILE%
git clone https://github.com/githunter333/CVApy.git
cd CVApy
```

The repository is private. The first time, a window asks you to sign in to
GitHub; choose **Sign in with your browser**. The GitHub account must have
been given access to the repository.

You should see `Receiving objects: 100%` and be left in
`C:\Users\<you>\CVApy`.

**Keep CVApy out of OneDrive.** On many Windows computers the Documents and
Desktop folders are synchronised to OneDrive. OneDrive locks files while it
uploads them and fills `results\` with copies. `C:\Users\<you>\CVApy`, as
above, is not synchronised.

## 4. Create the `cvapy` environment

One command (it is long; copy all of it). It downloads about 450 MB and takes
5 to 15 minutes:

```
conda create -y -n cvapy --override-channels -c conda-forge python=3.13 numpy scipy scikit-learn h5py matplotlib joblib pyside6 "pytorch=*=cpu*" pytest spyder-kernels=3.1
```

- `"pytorch=*=cpu*"` asks for the version of PyTorch without graphics-card
  support. CVApy does not use the graphics card, and the other version is
  several gigabytes. Keep the quotes.
- `spyder-kernels=3.1` is needed only to run CVApy from Spyder (section 7).
  It must match your Spyder: `3.1` is right for Spyder 6.1.
- Do **not** install anything into this environment with `pip install`,
  above all not PyTorch or PySide6. The pip builds bring their own copies of
  libraries that conflict with the conda ones, and Python then stops
  without a message.

The last lines should be:

```
# To activate this environment, use
#
#     $ conda activate cvapy
```

## 5. Check the installation

```
conda activate cvapy
python check_install.py
```

The prompt now starts with `(cvapy)`. The check takes up to a minute (longer
the first time, while Windows scans the new files) and prints one line per
item:

```
Python                                      OK    0.0 s  (3.13.x at C:\Users\<you>\miniforge3\envs\cvapy\python.exe)
package numpy                               OK  ...
...
report on bltimedatashort.txt               OK    3.0 s  (3 pages in C:\Users\<you>\CVApy\results\check_install)
All checks passed. Start the GUI with:  python cva_gui.py
```

The three PNG pages in `results\check_install` are a nonlinearity report on
the sample record; open them to see that plotting works.

For the full test suite (about two minutes; the count grows as tests are
added):

```
python -m pytest tests -q
```

The last line should read `94 passed` or more, with no `failed`. A few
"warnings" are normal.

## 6. Run CVApy

Every time you open a new Miniforge Prompt:

```
conda activate cvapy
cd %USERPROFILE%\CVApy
```

**The GUI:**

```
python cva_gui.py
```

The CVApy window opens. To try it on the sample record: press **Browse …**,
choose `bltimedatashort.txt`, then **Ladder of Models …** and **Run**.
`docs\CVApy_Users_Guide.docx` covers the GUI.

To start the GUI by double-clicking, save these three lines as `CVApy.bat`
on the desktop (Notepad, *Save as type: All files*). Change `miniforge3`
and `CVApy` if you installed elsewhere:

```
call "%USERPROFILE%\miniforge3\Scripts\activate.bat" cvapy
cd /d "%USERPROFILE%\CVApy"
python cva_gui.py
```

**A script** is run the same way, by name:

```
python runcvatext.py
```

Scripts that write pages without showing them print where they put them,
under `results\`.

**The example scripts** `run_blockhead.py`, `run_bridge.py`,
`run_r6dof_*.py` and `run_cva_pipeline.py` read test data that is not in the
repository. Copy the data to this computer and change the path near the top
of the script (the line that starts `DATA =`, `DIR =` or `WAVEFORMS =`).
Write a Windows path with forward slashes, or with an `r` before the
quotes:

```python
DATA = Path('C:/Data/r6dof')          # forward slashes, or
DATA = Path(r'C:\Data\r6dof')         # r'...' keeps the backslashes
```

Without the `r`, `'C:\Data\r6dof'` is read as `C:\Data` followed by a
carriage return (`\r`) and fails with a confusing error.

**Your own data in a script:** see *Running the nonlinearity analyses on
your own data* in `README.md`. Where the README writes
`MPLBACKEND=Agg python run_mytest.py`, on Windows type

```
set MPLBACKEND=Agg
python run_mytest.py
```

(in PowerShell: `$env:MPLBACKEND = "Agg"`). It stops figures from opening
on screen; the pages are still saved.

## 7. Run CVApy from Spyder

Spyder is a separate program with its own Python. It runs your code in a
**console** that can use any environment; you point it at `cvapy`.

1. **Install Spyder** from <https://www.spyder-ide.org> with its Windows
   installer (the standalone one, not into an environment). Note its version
   under **Help ▸ About Spyder**: 6.1.x goes with `spyder-kernels=3.1`.
   Spyder bundled with Anaconda works too.
2. **Point it at `cvapy`:** **Tools ▸ Preferences ▸ Python interpreter**,
   choose **Selected interpreter:** (not *Internal*), and pick or browse to
   `C:\Users\<you>\miniforge3\envs\cvapy\python.exe`. **Apply**, **OK**.
   (Older Spyder versions call it *Use the following Python interpreter*.)
3. **Restart the console:** **Consoles ▸ Restart kernel**, or close Spyder
   and open it again.
4. **Check it** by typing in the console:

   ```python
   import sys; print(sys.executable)
   ```

   It must print the `...\envs\cvapy\python.exe` path. If the console instead
   shows a red message that `spyder-kernels` is missing or the wrong
   version, it also shows the exact command to fix it. Run that command in
   Miniforge Prompt after `conda activate cvapy`, but write `conda install
   --override-channels -c conda-forge` where it says `pip install` or
   `conda install`.
5. **Open the CVApy folder:** **Projects ▸ New Project ▸ Existing
   directory**, choose `C:\Users\<you>\CVApy`. Spyder then lists the files
   on the left, and runs each file from its own folder, so `results\`
   appears inside CVApy.

**Running files:** open a file (for example `runcvatext.py` or
`cva_gui.py`) and press **F5** (Run). Spyder runs it in the current console,
from *the directory of the file being executed* (its default; see **Run ▸
Configuration per file** if it has been changed).

**The GUI from Spyder:** open `cva_gui.py` and press F5. What happens
depends on **Tools ▸ Preferences ▸ IPython console ▸ Plotting ▸
Graphics backend**:

- **Inline** (the default): the CVApy window opens and the Spyder console
  waits until you close it. Plots from your own scripts appear in Spyder's
  Plots pane.
- **Automatic** or **Qt**: the CVApy window opens and the console stays free
  for typing. Plots from scripts open in their own windows.

Either works, and F5 can be pressed again after closing the window. If the
CVApy window seems not to appear, look behind Spyder or on the taskbar.

**After `git pull`**, restart the console (**Consoles ▸ Restart kernel**)
so that Spyder does not keep using the old code.

## 8. Which environment am I in?

- **Miniforge Prompt:** the name in brackets at the start of the line,
  `(cvapy)`. If it says `(base)`, type `conda activate cvapy`.
- **Spyder:** the bottom status bar names the environment the console uses;
  or type `import sys; print(sys.executable)` in the console.
- **List all environments:** `conda env list`. The one marked `*` is
  active.

Keep CVApy's packages in `cvapy` only. Install nothing into `base`, and do
not run CVApy from another project's environment, even one that has most of
the packages.

## 9. Updating

```
conda activate cvapy
cd %USERPROFILE%\CVApy
git pull
python check_install.py
```

Then restart the GUI, or the Spyder console. If `git pull` complains that
local changes would be overwritten, you have edited a file that was also
changed on GitHub (often a `DATA =` line in a script). Copy your edited
script to a new name, then `git checkout -- <file>` and pull again.

To rebuild the environment from scratch (for example after a `pip install`
went wrong):

```
conda deactivate
conda env remove -n cvapy
```

and repeat step 4.

## 10. If something goes wrong

| What you see | What to do |
|---|---|
| `'conda' is not recognized as an internal or external command` | You are in Command Prompt or PowerShell. Open **Miniforge Prompt** from the Start menu |
| `CondaToSNonInteractiveError: Terms of Service have not been accepted` | You are in Anaconda/Miniconda and left out `--override-channels -c conda-forge`. Copy the command in step 4 exactly |
| `PackagesNotFoundError` in step 4 | A typing error in the long command, or a network proxy. Copy and paste it; on a company network ask IT for the proxy settings for conda |
| `ModuleNotFoundError: No module named 'PySide6'` (or numpy, sklearn, torch) | Not in the `cvapy` environment: `conda activate cvapy`, or in Spyder see section 7, step 2 |
| `python: can't open file '...\cva_gui.py'` | Not in the CVApy folder: `cd %USERPROFILE%\CVApy` |
| Python stops without a message when the network fit or ladder starts, or `OSError: [WinError 126]` mentioning `torch` or a `.dll` | PyTorch came from pip. Remove and recreate the environment (section 9) |
| `qt.qpa.plugin: Could not find the Qt platform plugin "windows"` | PySide6 or PyQt was installed with pip into `cvapy`. Recreate the environment (section 9) |
| Spyder console: *spyder-kernels is not installed / the wrong version* | Run the command Spyder shows, in Miniforge Prompt in the `cvapy` environment (section 7, step 4) |
| Spyder: `RuntimeError: Please destroy the QApplication singleton` | Your CVApy is older than this guide: `git pull`. Meanwhile **Consoles ▸ Restart kernel** before each run of the GUI |
| A script cannot find its data, or `SyntaxError: (unicode error) 'unicodeescape'` | Fix the path at the top of the script; see the `r'...'` note in section 6 |
| The first run is very slow | Windows Defender scans each new file once. Later runs are faster |
| The GUI stops responding | Press **Stop** and wait. If that fails, close the Miniforge Prompt window, or end `python.exe` in Task Manager |
| A `.mat` file is refused as version 7.3 | In MATLAB, save it again with `save(..., '-v7')` |

When asking someone for help, send the whole text of the Miniforge Prompt
window (right-click the title bar ▸ **Edit ▸ Select All**, then Enter to
copy), the output of `python check_install.py`, and the GUI's log pane.
