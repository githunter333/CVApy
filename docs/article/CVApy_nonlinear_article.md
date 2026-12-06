---
title: "Detecting and Measuring Structural Nonlinearity from Vibration Records: Local Canonical Variate Analysis, a Ladder of Models, and Modal Amplitude and Coupling Tests in CVApy"
author: "N. Hunter"
date: "Draft, December 2026"
---

# Abstract {-}

Many tests of structures record time histories, transient or random, but analyse them with methods that assume the structure is linear. This paper describes CVApy, an open Python code that looks for departures from linearity in those records and measures them. It has four layers.

- **Indicators from spectra and higher-order spectra.** Non-coherent and out-of-band response, skewness and kurtosis, and quadratic and cubic phase coupling.
- **A local canonical variate analysis (LCVA).** It fits a linear state-space model to the neighbourhood of each window of the record and tracks the modes of those models against time and response level.
- **A ladder of models.** It fits the record at the full sample rate and at each halving of it, and keeps only the poles that several fits agree on.
- **A page of amplitude and coupling tests.** For each agreed mode it gives the frequency and damping against the mode's own amplitude. It also tests whether a fast mode's frequency follows the motion of a slower mode. For a free decay this is done moment by moment from the record. For a record driven throughout, it is done with models fitted to samples sorted by amplitude.

A small recurrent network model, read by a secant rather than a tangent linearisation, gives a second estimate.

The methods are shown on three data sets:

- **Simulated six-mass chains under random base input,** with cubic, bilinear and dead-zone joints. They are classified correctly. The cubic chain hardens by 0.4 to 1.7% per doubling of modal amplitude, and two of its modes follow the size of the fundamental's motion.
- **Hammer ringdowns of a jointed dumbbell.** The axial mode softens by 0.3 to 0.7% with amplitude, and its frequency swings by up to 60 Hz in step with a rocking mode near 100 Hz. The solid specimen shows neither effect.
- **A six-degree-of-freedom shaker test of a "blockhead" fixture under random input.** It is close to linear: the largest trusted change in frequency is −0.18% over a five-fold range of amplitude, and no mode pair is coupled. Damping falls with amplitude in three modes.

The paper closes with the limits of the methods and with work still open.

# Introduction

Structural joints, interfaces, fasteners and fixtures make most built-up structures somewhat nonlinear. In vibration testing, the evidence of nonlinearity is a modal frequency or damping that changes with level, response the measured input does not explain, harmonics, and interaction between modes. Most of this evidence sits in the time histories that are recorded anyway. It is usually lost because the records are reduced to spectra and frequency response functions at the outset. Reviews of nonlinear system identification in structural dynamics [1, 2] describe a three-step path: detection, characterisation and parameter estimation. They also describe how few tools carry a practising test engineer along it with records as they are taken in a laboratory: multiple inputs, many responses, random or transient excitation, and no model of the structure in hand.

CVApy was written for that situation. Its starting point is canonical variate analysis (CVA), a subspace method that finds the states of a linear system as the combinations of the past that best predict the future [3, 4]. Applied locally, to short stretches of the record or to neighbourhoods of similar response, CVA gives a family of linear models. How those models differ along the record is a direct measure of how the structure departs from linearity. Around this core the code adds three groups of tools:

- **Model-free indicators** from spectra and higher-order spectra [5].
- **A "ladder" of models at several sample rates.** No single rate and model order suits a slow mode beside a fast one.
- **Two direct tests on the modes found.** One is frequency against the mode's own amplitude. The other is coupling between a fast mode and a slower one.

Network models of the NARX type [6] are included as a second, nonlinear estimate. Their local linearisation is read so that it agrees with the frequency at which the response actually oscillates.

The questions the code is built to answer are simple ones a test engineer asks:

- Is the structure linear at the levels tested?
- If not, which modes change, by how much and in which direction (softening or hardening)?
- Is the change a property of the mode's own amplitude, or of another mode's motion (coupling)?
- Does the nonlinearity look symmetric (cubic stiffness, free play) or asymmetric (different in tension and compression)?
- Does the structure keep one state, or switch between two?

This paper sets out the methods and then shows them on transient and random records, simulated and measured. Section 2 describes the methods. Section 3 describes the data. Sections 4 to 6 give results for random simulations, transient measurements and a random measurement. Section 7 discusses the limits, and Section 8 concludes.

# Methods

## Overview

CVApy is a set of Python modules with a desktop interface (Qt) that runs them on a record and draws each result as a labelled page of plots. Records are read from text files, MATLAB `.mat` files and Universal File Format (UFF/UNV dataset 58) files. Inputs and responses may come in one file or in two. Table 1 lists the analyses.

| Analysis | Module | Question |
|---|---|---|
| Coherent and non-coherent spectra | `cva_spectra` | How much of each response is explained linearly by the measured inputs; energy above the excitation band; skewness and kurtosis |
| Non-coherent response in time | `cva_residual` | When the unexplained response occurs, and how it scales with level |
| Modes against level | `cva_level` | Whether in-band modal frequency and damping follow response level |
| Peaks above the band | `cva_bands` | Frequency, damping and location of response peaks above the excitation band |
| Higher-order spectra | `cva_hos` | Quadratic (asymmetric) or cubic (symmetric) phase coupling |
| Regimes | `cva_regimes` | One state, or two states at the same level |
| Local CVA sweep | `cva_run`, `cva_phi_cluster` | Local linear models along the record; model order; mode tracks |
| Ladder of models | `cva_ladder` | Poles that fits at several sample rates and orders agree on |
| Amplitude and coupling | `cva_coupling` | Frequency and damping against modal amplitude; fast mode frequency against slow mode motion |
| Network fit | `cva_nn`, `cva_nn_run` | A nonlinear one-step predictor and its local linear models |

Table: Table 1. The analyses in CVApy.

## Spectral and higher-order indicators

With inputs $u$ and responses $y$, the response spectral density at each channel is split into the part coherent with the inputs (the multiple coherence times the spectrum) and the remainder. A linear system with low noise has little non-coherent response within the excitation band and little response above it. The non-coherent part is also turned back into a time history by passing the measured inputs through the estimated frequency response and subtracting the result from the measured response. A level exponent, the slope of the residual's local rms against the response's local rms on logarithmic axes, separates three cases:

- residual growing faster than the response (cubic-like stiffening);
- growing in proportion to it (tension and compression stiffness differ);
- greatest at low level (free play or a dead zone).

Phase coupling between frequencies is tested with the bicoherence

$$
b^2(f_1,f_2)=\frac{\left|\mathrm{E}\left[X(f_1)X(f_2)X^*(f_1+f_2)\right]\right|^2}{\mathrm{E}\left[|X(f_1)X(f_2)|^2\right]\mathrm{E}\left[|X(f_1+f_2)|^2\right]}
$$

and with a slice of the tricoherence at $(f_1, f_1, f_2)\rightarrow 2f_1+f_2$. Each cell is judged against its own floor, estimated from the record. Quadratic coupling marks an asymmetric nonlinearity, such as stiffness that differs in tension and compression. Cubic coupling without quadratic coupling marks a symmetric one, such as a cubic spring or free play.

## Local canonical variate analysis

For lag $L$, the past and future vectors at sample $k$ are

$$
\mathbf p_k=\left[y_{k-1}^{\mathsf T},\dots,y_{k-L}^{\mathsf T}\right]^{\mathsf T},\qquad
\mathbf f_k=\left[y_{k}^{\mathsf T},\dots,y_{k+L-1}^{\mathsf T}\right]^{\mathsf T}.
$$

CVA forms the singular value decomposition

$$
\Sigma_{pp}^{-1/2}\,\Sigma_{pf}\,\Sigma_{ff}^{-1/2}=U S V^{\mathsf T}
$$

and takes the states as the first $n$ canonical variates of the past, $\mathbf x_k=U_n^{\mathsf T}\Sigma_{pp}^{-1/2}\mathbf p_k$ [3]. In the local form, the covariances are computed over $N$ neighbouring windows rather than the whole record. CVApy offers three choices of neighbour:

- windows whose past looks most like the current one ("shape");
- windows nearest in time ("time"), which suits a structure that changes during the record;
- windows at the nearest response level ("level"), which suits stiffness or damping that depends on amplitude.

When the input is measured, the input history over each neighbour's window is regressed out of the past and future blocks before the canonical step, and the local model is fitted as

$$
\mathbf x_{k+1}=\Phi\,\mathbf x_k+G\,\left[u_{k+1},u_k,\dots,u_{k+1-L}\right]^{\mathsf T}.
$$

The poles of $\Phi$ are then those of the structure rather than of the structure driven by an input the model cannot see. On a simulated linear chain (true mode 471.49 Hz, 1.57% damping) this reduced the scatter from window to window from ±3.8 Hz and ±2.0% to ±0.02 Hz and ±0.003%. Each eigenvalue $\lambda$ of $\Phi$ gives a continuous-time pole $s=f_s\ln\lambda$, a frequency $|s|/2\pi$ and a damping ratio $-\mathrm{Re}(s)/|s|$.

**Window width.** The width of the local model is set by two numbers chosen by the user, not found from the data: the number of lags $L$, the length of each past window, and the number of neighbours $N$, the windows each local model is fitted from (about a thousand by default). Only with neighbours by time is the model local in time, spanning about $N+L$ samples centred on the current one. With neighbours by shape or by level it is local in response, and its neighbours may come from anywhere in the record. The choice is a trade between scatter and resolution: more neighbours give steadier poles but blur a change along the record (by time) or across levels (by level). The lags should span at least a cycle or two of the slowest mode of interest, and the record must hold more than $N+L$ samples.

Two outputs of the sweep are used as indicators.

- **Model order.** Once the input is accounted for, a linear structure needs two states per excited mode and no more. Each window records the order its data support at a fixed singular-value tolerance. An order above that of a linear record of the same structure is response the input does not explain. How the order varies from quiet to loud windows separates a dead zone, which needs extra states when quiet, from a stiffening spring, which needs them when loud.
- **Mode tracks.** Each window's poles are matched to reference frequencies held by at least a given share of the windows. Frequency and damping are then tracked against time and against response level. After the smooth trend with level is removed, each track is tested for two separate, persistent clusters. Two clusters at the same level would indicate two states, as when a joint switches.

## A ladder of models

A model with a few lags resolves a mode well only when the mode has a moderate number of samples per cycle. No single sample rate suits a record with a mode at 100 Hz and another at 1200 Hz. The ladder fits the record at the full rate $f_s$ and at each halving $f_s/2^r$ (the rungs), each with three and four lags, and from each rung keeps only the poles with 5 to 20 samples per cycle. The top rung also keeps faster poles, down to 2.5 samples per cycle, since no rung above it can see them. Neighbouring rungs overlap in frequency, so a mode is seen by several runs.

Each run is a linear model fitted to a sliding window of 240 samples. The window is the same number of samples at every rung, so it doubles in duration with each halving of the rate; the width in time is chosen, in effect, by the rung at which a mode is read. A rung is used only if the record holds at least four windows at its rate. At each of 80 times along the record, the poles of all runs are grouped by frequency (within 3%) and mode shape (modal assurance criterion of 0.7 or more). A group is kept when at least two runs, and at least half of the runs whose band holds that frequency, belong to it. The range of the group over the runs is a first measure of how well the pole is known. This is the stabilisation diagram of experimental modal analysis, extended across sample rates and along time. The agreed poles are grouped along time into modes. With a measured input, the decimated rungs are given the input a few samples ahead, since after low-pass filtering and thinning the response at a sample depends on input on both sides of it.

## Frequency and damping against modal amplitude, and coupling between modes

For each mode the ladder agrees on, the responses are projected on the mode's shape (at unit length) to give a modal signal $q(t)$, and the mode's amplitude is taken from that signal. Two procedures follow, chosen by the record: responses alone that die away are read as a free decay, and anything else as driven.

**Free decay.** The modal signal is filtered to a band about the mode, and its instantaneous frequency is the rate of change of the phase of the analytic signal [7], averaged over several cycles. The frequency is drawn against the mode's own amplitude as a change in per cent from its value at low amplitude. For coupling, the fast mode's instantaneous frequency is kept moment by moment, not averaged, and is regressed on the slow mode's signal at a fitted phase lag:

$$
f_{\mathrm{fast}}(t)-\bar f_{\mathrm{fast}}=\kappa\,q_{\mathrm{slow}}(t-\tau).
$$

A pair is marked coupled when the correlation is 0.5 or more and the swing is at least 0.05% of the fast frequency. Moment-by-moment reading is essential here. The ladder's own windows are longer than a slow cycle and average the modulation away.

**Driven record.** Under random input the response at any moment is mostly forced, and a mode's frequency cannot be read from the phase of its signal. The record is instead taken at the rung where the mode has 8 to 16 samples per cycle. Its samples are sorted by the mode's amplitude into eight bins of equal count, and a linear model with four lags and the measured input is fitted to each bin. Its pole gives the mode's frequency and damping at that amplitude. Error bars come from leaving out a fifth of each bin in turn. The change is reported per doubling of amplitude,

$$
f(a)=f_0\left[1+c\,\log_2(a/a_0)\right],
$$

and a trend is called when $c$ is significant and the total change exceeds 0.1%. For coupling, the samples are sorted instead by the slow mode's signal. The fast mode's frequency is read in each bin and fitted by

$$
\delta f_{\mathrm{fast}}=\beta_1\,q_{\mathrm{slow}}+\beta_2\,q_{\mathrm{slow}}^2.
$$

A linear term means the fast mode follows the sign of the slow motion, as a joint that opens one way would. A quadratic term means it follows only the size of the slow motion, as a cubic spring would. A pair is marked coupled when either coefficient is four standard errors or more and the swing is at least 0.05% of the fast frequency.

## A network model, and reading it by secant

As a second, explicitly nonlinear estimate, CVApy fits a one-step predictor that is a linear autoregressive model plus a small feed-forward network on what the linear model leaves. The network has optional far lags, an optional measured input, and an optional scale-free form. Local frequency and damping come from a linearisation of the fitted model along the record. The obvious linearisation, the network's Jacobian averaged over a window (the tangent reading), weights every instant of a cycle equally. The frequency at which a response actually oscillates weights each instant by the size of the motion. CVApy therefore fits a linear model, by least squares, to the network's own predictions over the window and takes its poles (the secant reading). On a simulated softening Duffing ringdown the tangent reading overstated the softening about twofold. The secant reading agreed with zero crossings to within 0.1 Hz (Table 2).

| Amplitude | True (zero crossings), Hz | Tangent reading, Hz | Secant reading, Hz |
|---|---|---|---|
| 0.88 | 96.62 | 95.56 | 96.54 |
| 0.51 | 97.53 | 96.81 | 97.52 |
| 0.23 | 97.90 | 98.00 | 98.08 |

Table: Table 2. Single mass on a softening cubic spring, free decay: frequency read from the network by tangent and by secant.

# Data

## Simulated six-mass chains (random base input)

Eight records of a six-mass chain driven at its base by random acceleration, sampled at 2500 Hz for 60 s, with the base acceleration recorded. One spring, between masses 3 and 4, is varied:

- linear;
- linear at five times the level;
- 10% and 80% softer in tension than in compression;
- a dead zone;
- three cubic (hardening) springs of increasing strength, the strongest at five times the level.

The linear chain has in-band modes at 58.56, 173.23, 263.17 and 373.46 Hz. The record files are named `r6dof…out.dat`; the cubic record referred to below is `r6dofcubic2out`.

## Dumbbell hammer ringdowns (transient)

Forty-seven hammer-impact ringdowns of a dumbbell specimen, sampled at 20 kHz, with the hammer force and eight accelerometers (four on each mass: top, bottom, left and right). Specimen ID0 is solid. ID1 to ID9 are jointed specimens, each with up to five load cases (LC1 to LC5). Two modes dominate:

- an axial mode, near 1390 Hz on the solid specimen and 1120 to 1210 Hz on the jointed ones;
- a rocking mode, at 145 Hz on the solid specimen and 81 to 112 Hz on the jointed ones, in which the left and right accelerometers move in opposition.

The records were analysed from just after the impact, with responses only.

## Six-degree-of-freedom blockhead test (random)

A 23 s record at 12,800 Hz from a six-degree-of-freedom shaker table carrying a "blockhead" fixture, with random excitation from 2 to 2031 Hz. The six table motions (three translations and three rotations, computed from the base-plate accelerometers) are the inputs. The responses are the twelve target accelerometer channels on the block (three axes at each of four corners). The full record also has base-plate, nut and under-block channels, which were used in the spectral survey.

# Results: random excitation, simulated

## Indicators and the local CVA sweep

The model-free indicators sorted the eight simulated records correctly:

- Out-of-band energy is concentrated at mass 4, next to the nonlinear spring.
- Skewness appears only for the joints that differ in tension and compression.
- The higher-order spectra classify every record correctly (Figure 1): quadratic and cubic coupling for the bilinear joints (asymmetric), cubic coupling alone for the cubic and dead-zone records (symmetric), and neither for the linear record.
- Every record reads one state; no record switches between two.

![Figure 1. Higher-order spectral test on five of the simulated records, at each of the six masses. Bars are the most significant cell of the bicoherence (left) and tricoherence slice (right) as a multiple of its own noise floor; a value above 30 is called present. The bilinear joints show quadratic coupling (asymmetric); the cubic and dead-zone joints show cubic coupling without quadratic.](figures/compare_types.png){width=6.5in}

The model order of the local CVA sweep is itself an indicator (Figure 2). With the input in the fit, both linear records need exactly six states, three modes, in every window and at both levels. Every nonlinear record needs more, by 2 to 20 states. The one exception is the 10% tension loss with neighbours chosen by shape. The quiet and loud thirds of the record separate the types:

- The dead zone needs 22 states when quiet and 8 when loud. At low amplitude the system sits inside the gap and behaves as a different linear system.
- The cubic spring needs 12 states when quiet and 20 when loud.

Classified by order and by which modes are present, the dead-zone record splits into two conditions:

- quieter, 56% of the time, order 19, with modes at 678, 746 and 915 Hz present;
- louder, 44% of the time, order 8.

![Figure 2. Model order the data support in each window of the local CVA sweep, for the eight simulated records and three choices of neighbour (bar: median; whisker: 10th to 90th percentile of windows). The dashed line is the linear record's order of six.](figures/sweep_orders.png){width=6.5in}

## Hardening of the cubic chain

Tracked against the response level of each block, the modes of the cubic record rise with level and meet the linear frequencies at the quiet end (Figure 3). The 59 Hz mode rises 0.48% per doubling of level and the 173 Hz mode 1.22%. Neither mode changes on the linear records at one and five times the level.

![Figure 3. Modal frequency and damping against response level, block by block, for the linear record at two levels and the cubic record. The linear records give flat lines; the cubic record's 59 Hz and 173 Hz modes harden.](figures/level_cubic.png){width=6.5in}

The ladder agreed on five modes in the cubic record: 58.97, 175.4, 267.1, 406.3 and 524.8 Hz. The amplitude page (Figure 4) gives each mode's frequency against its own amplitude. Every mode hardens, by 0.30% to 1.65% per doubling (Table 3). The 406 and 525 Hz modes lie above the linear chain's in-band modes and are not found in the linear record. Damping also changes with amplitude: it falls in the 406 and 525 Hz modes and rises slightly in the 59 Hz mode.

| Mode, Hz | Frequency change per doubling of amplitude | Total change over the range read | Amplitude range | Damping, % | Damping change per doubling, points |
|---|---|---|---|---|---|
| 58.97 | +0.39 ± 0.05% | +0.84% | 4.4 to 22 | 0.20 | +0.06 ± 0.01 |
| 175.4 | +0.47 ± 0.10% | +1.65% | 3.5 to 25 | 0.08 | −0.03 ± 0.02 |
| 267.1 | +1.65 ± 0.34% | +2.52% | 0.74 to 2.6 | 2.33 | −0.49 ± 0.18 |
| 406.3 | +1.17 ± 0.10% | +5.02% | 0.34 to 6.6 | 2.04 | −0.56 ± 0.04 |
| 524.8 | +0.30 ± 0.05% | +2.36% | 0.035 to 1.6 | 0.31 | −0.14 ± 0.02 |

Table: Table 3. Six-mass cubic chain under random base input (`r6dofcubic2out`): frequency and damping against modal amplitude from models fitted to amplitude-sorted samples.

![Figure 4. Amplitude and coupling page for the cubic chain under random input. Top left: frequency against each mode's own amplitude (rising to the right is hardening). Bottom left: damping. Top middle: coupling grid, swing of each fast mode's frequency over the slow mode's motion, coloured by standard errors, coupled pairs boxed. Top right: the 175.4 Hz mode's frequency against the 58.97 Hz mode's signal, with the line and parabola fitted. Bottom right: each mode's amplitude along the record.](figures/amp_r6dofcubic2out.png){width=6.5in}

## Coupling between modes in the cubic chain

Two pairs are marked coupled. The 175.4 Hz mode's frequency swings by 4.7 Hz (2.7%) over the motion of the 58.97 Hz mode, at 9.2 standard errors. The 267.1 Hz mode's frequency swings by 10.9 Hz (4.1%), at 6.5 standard errors. In both, the fast frequency lies on a parabola in the slow mode's signal (Figure 4, top right): it follows the size of the slow motion, not its sign, as a symmetric cubic spring requires. The linear record shows no trend in any mode (0.00% in the strong modes) and no coupled pair.

A fast mode that follows the size of a slow mode's motion is hard to tell from the system simply being at a higher level overall, since the two move together under random input. Under random input, coupling and amplitude dependence are best read together, as here.

## The network, and the secant reading on random data

A network fitted to the cubic record had seemed to miss the hardening of the 59 Hz mode. The cause was the reading, not the network (Table 4). Read by secant, the network agrees with the CVA sweep for the two lowest modes. Above 260 Hz the secant reading was no better than the tangent reading on this record.

| Mode | Local CVA sweep | Network, tangent reading | Network, secant reading |
|---|---|---|---|
| 59 Hz | +0.38% | +0.01% | +0.39% |
| 177 Hz | +1.06% | +0.89% | +1.00% |

Table: Table 4. Cubic chain: change in frequency per doubling of level from the local CVA sweep and from the network.

# Results: transient excitation, measured (dumbbell ringdowns)

## Softening of the axial mode along the decay

A free decay sweeps through amplitude by itself, so each ringdown is a test at many levels. Fitted to the responses alone, the network gives the axial mode's frequency along the ringdown. Zero crossings of the mean acceleration give a direct check (Table 5, Figure 5). On the jointed specimens the frequency is lowest just after the impact and rises as the response decays, which is softening. The solid specimen's axial mode stays at 1390 Hz. On ID9-LC5 the damping also falls along the decay, from 0.5% to about 0.13% of critical.

| Record | Network, responses only | Zero crossings | rms difference |
|---|---|---|---|
| ID0-LC1 (solid) | 1389.7 → 1390.6 Hz | 1389.8 → 1390.8 Hz | 0.14 Hz |
| ID1-LC1 (jointed) | 1184 → 1207 Hz | 1185 → 1206 Hz | 3.0 Hz |
| ID9-LC5 (jointed) | 1122 → 1142 Hz | 1130 → 1142 Hz | 2.3 Hz |

Table: Table 5. Axial mode frequency at 20 kHz from just after the impact to the end of the fitted window.

![Figure 5. Jointed dumbbell ID9-LC5: frequency (top) and damping (bottom) of the axial mode along the ringdown, from the network's local models with and without the hammer force, and from zero crossings of the mean acceleration. The frequency rises as the response decays (softening).](figures/ID9-LC5_mode.png){width=6.5in}

## The ladder on a ringdown

With the eight accelerometers and responses only, the ladder (twelve runs, 20,000 down to 625 Hz) agreed on these modes:

- **ID1-LC1:** the rocking mode at 98.3 Hz; its second harmonic at 197.3 Hz, which the method reports as a mode; modes at 915 and 937 Hz; and the axial mode at 1211 Hz (Figure 6).
- **ID0-LC1 (solid):** the same structure, with the rocking mode at 145.2 Hz and the axial mode at 1390 Hz.

No setting was chosen for the record. The axial mode of ID1-LC1 decays fast, and the ladder follows it for the first 0.6 s. The rocking mode persists to the end of the record.

![Figure 6. Ladder of models on the jointed dumbbell ID1-LC1. Left: every run's poles and the band it keeps, from 20 kHz down to 625 Hz. Middle: the poles the runs agree on, frequency and damping against time. Right: mode shapes over the eight accelerometers.](figures/ladder_ID1-LC1.png){width=6.5in}

## Frequency against amplitude, and coupling of the axial and rocking modes

The amplitude page for ID1-LC1 (Figure 7) shows both effects:

- **Softening of the axial mode with amplitude.** The 1211 Hz mode is 0.57% lower at its largest amplitude than at its smallest, with a rank correlation of −0.98.
- **Hardening of the rocking mode.** The 98.3 Hz mode rises by 1.09% over its amplitude range, with a rank correlation of +1.00.
- **Coupling.** The axial frequency follows the rocking motion with a correlation of 1.00 and a slope of 70 Hz per unit of the rocking mode's signal, a swing of 59.8 Hz at the start of the record. The two are in phase. Within each rocking cycle the axial frequency rises with the rocking motion one way and falls with it the other way (Figure 7, bottom right). Over twelve rocking cycles the modulation is reproduced almost exactly by 70 Hz per unit times the rocking mode's motion.

The solid specimen (Figure 8) shows neither effect. The axial mode changes by −0.04% over a 46-fold range of amplitude. The strongest pair has a correlation of 0.25 and a swing of 0.06 Hz, and no pair is marked coupled.

![Figure 7. Amplitude and coupling page for the jointed dumbbell ID1-LC1 (free decay). Top left: frequency against each mode's own amplitude; lines from the record, crosses from the ladder. Bottom left: damping from the ladder. Top middle: correlation of each fast mode's frequency with each slow mode's motion; the boxed cell is coupled. Top right: the 1211 Hz mode's frequency against the 98.3 Hz mode's motion, moment by moment. Bottom right: the same pair along time, first twelve rocking cycles.](figures/amp_ID1-LC1.png){width=6.5in}

![Figure 8. The same page for the solid dumbbell ID0-LC1. The axial mode is level with amplitude, and no pair is coupled (strongest correlation 0.25, swing 0.06 Hz).](figures/amp_ID0-LC1.png){width=6.5in}

Table 6 compares four jointed records and the solid one. The swing found from the page agrees with an earlier measurement, made by Hilbert transform of a 440 Hz band about the axial mode, to within about 3 Hz. Its size orders the specimens in the same way as the second harmonic of the rocking motion does (Section 5.5).

| Record | Axial swing with rocking, Hz | Earlier measurement, Hz | Correlation | Axial frequency with amplitude | Rocking frequency with amplitude |
|---|---|---|---|---|---|
| ID1-LC1 | 59.8 | 57 | 1.00 | −0.57% | +1.09% |
| ID4-LC1 | 50 | 47.6 | 1.00 | −0.57% | +0.30% |
| ID1-LC5 | 23.7 | 23.3 | 0.99 | −0.67% | — |
| ID9-LC1 | 1.7 | 1.6 | 0.93 | −0.29% | −0.09% |
| ID0-LC1 (solid) | none marked | 0.1 | 0.25 | −0.04% | −0.01% |

Table: Table 6. Dumbbell ringdowns: coupling of the axial mode to the rocking mode, and change of frequency with amplitude.

## Why the number of lags decides whether a model shows coupling

The network shows the same modulation, but only with few lags (Figure 9). With 4 lags at 5 kHz its local models swing with the rocking motion (62 Hz per g, against 69 Hz per g by Hilbert transform). With 16 lags they swing by about 1 Hz. The reason is that a mode modulated at a steady rate can be written exactly as a linear system of higher order: a carrier and its sidebands. With many lags the linear part of the model takes that description, and little error is left for the network to learn from. A simulation with a known modulation of ±54 Hz confirmed this: 3 lags recovered the swing (−55 Hz per g against −60), and 16 lags did not. Fewer lags, however, lose the slow rocking mode. That is a reason for the ladder: each mode is read at the rate where a few lags span a useful part of its cycle.

![Figure 9. Axial mode frequency within the rocking cycle, from network models with few and many lags (5 kHz, responses only). Left: ID1-LC1 measured. Right: simulation with a known modulation. Bottom: the same frequency against the rocking acceleration, with the slope fitted.](figures/id1_modulation.png){width=6.5in}

## The rocking harmonic and the form of the joint

The rocking motion of the jointed specimens carries a second harmonic:

| Specimens | Second harmonic, % of the rocking fundamental | Axial swing |
|---|---|---|
| ID1 to ID6 | 1.7 to 10% | 8 to 68 Hz |
| ID7 to ID9 | 0.3 to 1.2% | 0.4 to 7 Hz |
| ID0 (solid) | none | 0.1 Hz |

The solid specimen has the same accelerometers and the same rocking amplitude, so the harmonic is not from the instruments. Within ID1 to ID6, the axial swing grows with the rocking amplitude (correlation 0.86).

An even harmonic, and an axial modulation that occurs once per rocking cycle rather than twice, both need a joint that differs between the two directions of rocking. That is, a joint that is stiffer in compression than in tension.

How the harmonic scales with amplitude along each decay indicates the shape of that difference (Figure 10). A sharp bilinear joint gives a fixed share, which is power 0 in amplitude. A smooth force-deflection curve whose nonlinear part is quadratic gives a share in proportion to amplitude, which is power 1. Seven of eleven records lie between 0.8 and 1.2, and nine are clearly above 0. The joint is therefore asymmetric but smooth, rather than sharply bilinear. On a simulated chain with a joint of this kind, smooth and asymmetric with Iwan-type hysteresis [8], the plain network was the best form at every level, and a scale-free form, which helps a sharply bilinear joint, was worse.

![Figure 10. Second harmonic of the dumbbell rocking mode against its amplitude, along each decay, with the power of amplitude fitted for each record. Dashed: in proportion to amplitude (smooth curve). Dotted: a fixed share (sharp bilinear).](figures/harmonic_vs_amplitude.png){width=6.5in}

# Results: random excitation, measured (blockhead test)

## Indicators

The spectral and higher-order survey of the blockhead record found three things:

- **A harmonic everywhere.** A second harmonic of the mode near 1150 Hz (1162 + 1162 → 2325 Hz) and a third near 3490 Hz appear on every block, nut and base channel and on the table inputs. Their quadratic coupling is 80 to 200 times its noise floor (Figure 11).
- **One unusual channel.** The south-west under-block accelerometer is the only block channel with a large share of response above the band (24%), with skewness 0.24 and excess kurtosis 0.85. Its one-sided spikes suggest contact at that corner or a loose sensor mount.
- **One slow drift.** The peak near 2300 Hz on the base plate grows by about 5 dB over the 23 s, while the 1150 Hz mode itself and the block channels do not change.

Every other channel was steady, with in-band power within 0.4 dB from the first third of the record to the last.

![Figure 11. Blockhead test: frequency coupling at the south-west under-block channel. Top: quadratic (left) and cubic (right) coupling maps, with in-band modes dotted. Bottom: the most significant cell at every block channel as a multiple of its floor. Quadratic coupling at the 1150 Hz mode and its harmonic is present on every channel.](figures/blockhead_coupling_A17-X.png){width=6.5in}

## The ladder and the amplitude page

With the six table motions as inputs and the twelve block channels as responses, the ladder (eighteen runs, 12,800 down to 50 Hz) agreed on nine modes (Figure 12, Table 7). The ladder and the amplitude page together took about 35 s.

![Figure 12. Ladder of models on the blockhead record (six inputs, twelve responses). Left: every run's poles and band. Middle: agreed frequency and damping against time. Right: mode shapes.](figures/ladder_blockhead.png){width=6.5in}

| Mode, Hz | Damping, % | Found at | Frequency against amplitude, per doubling | Over the range read | Damping against amplitude |
|---|---|---|---|---|---|
| 77.4, 78.1 | 0.30, 0.27 | 80 of 80 times | not read | — | not read |
| 157.3 | 3.1 | 61 of 80 | not read | — | not read |
| 212.1 | 1.1 | 80 of 80 | −0.03 ± 0.02% | −0.08%, no clear trend | falls, −0.37 points per doubling |
| 635.7 | 0.77 | 80 of 80 | +0.04 ± 0.02% | +0.10%, no clear trend | falls, −0.10 per doubling |
| 671.6 | 0.61 | 80 of 80 | −0.06 ± 0.02% | −0.16%, softening | falls, −0.05 per doubling |
| 1147 | 0.45 | 80 of 80 | −0.09 ± 0.02% | −0.18%, softening | no change |
| 2333 | 6.6 | 21 of 80 | −1.85 ± 0.32% | −6.3%, not trusted | falls |
| 3513 | 11 | 24 of 80 | not read | — | not read |

Table: Table 7. Blockhead test: modes agreed by the ladder, and frequency and damping against modal amplitude.

The amplitude page (Figure 13) shows a structure close to linear in frequency. The largest change trusted is a softening of 0.18% of the 1147 Hz mode over a five-fold range of its amplitude, and 0.16% for the 672 Hz mode. These are small, but they are three and five standard errors from zero. The softening of the 1147 Hz mode fits the strong harmonic of that mode found by the higher-order spectra.

Damping falls with amplitude in the 212, 636 and 672 Hz modes. For the 212 Hz mode it falls by about a third of its value per doubling.

No pair of modes is coupled. The surest pair, 2333 Hz with 671.6 Hz, is 2.4 standard errors from zero, against the four required.

The 2333 Hz reading, a 6.3% softening with damping from 18% down to 7.5%, is not trusted. That pole lies above the 2031 Hz top of the excitation, is found at only a quarter of the times, and is heavily damped. It is near twice the 1147 Hz mode, so it may be the harmonic rather than a structural mode.

The closely spaced pair at 77 and 78 Hz is steady and lightly damped on the ladder, but was not read on the amplitude page.

![Figure 13. Amplitude and coupling page for the blockhead record (random, six inputs). Top left: frequency against each mode's own amplitude. Bottom left: damping. Top middle: coupling grid, nothing boxed. Top right: the surest pair, not coupled. Bottom right: each mode's amplitude along the record.](figures/amp_blockhead.png){width=6.5in}

Mode-by-level tracking from the local fits and the amplitude page do not agree on the 636 Hz mode. The tracking, against the overall block level over a range of only 1.5, gave about −0.7% per doubling. The amplitude page, against the mode's own amplitude over a six-fold range, finds no clear trend (+0.04 ± 0.02% per doubling). The regime test on the same record finds one state, with the 636, 672 and 1147 Hz modes 0.07 to 0.14% apart between the quiet and loud halves of the record. The modal-amplitude reading covers the wider range and is preferred, but the difference is not resolved.

## Further records

Two other records were read through the same pages:

- **A UFF ringdown of a frame.** Force and response were in two files. The 42 Hz mode softens by 1.4% over the decay.
- **Bench "loose part" tests of a bridge structure under random force.** A rattling part was found by kurtosis (excess kurtosis 1.07, residual kurtosis 13.4) and by a flat non-coherent floor above the band. It was not found by the coupling test, because impacts are broadband and not harmonics of a mode.

The tools that read a mode's frequency say nothing about such a part; the statistical indicators do.

# Discussion

**Transient and random records need different readings.** In a free decay, a mode's signal is the mode alone, and its instantaneous frequency is a direct measurement. Reading it moment by moment resolves coupling within a single slow cycle. In a driven record, the signal at any moment is mostly forced response, so the frequency must come from a model. Sorting samples by amplitude, or by another mode's signal, before fitting turns the record into many tests at fixed levels. The price is the loss of time resolution within a cycle. Coupling under random input therefore appears as a dependence on the slow mode's signal, not as a time history of the fast frequency.

**Sample rate and model order matter as much as the model.** A model with spare lags absorbs a steady modulation as extra linear poles, and a model with too few lags cannot see a slow mode. The ladder answers this with a range of rates and a consensus across them, as a stabilisation diagram does across orders. It found the modes of all three data sets with its default settings. It also reports a strong harmonic as a mode (197 Hz on the dumbbell). That is a known limit of any consensus of linear fits, and it is caught here only because the harmonic sits at exactly twice a mode.

**Coupling is a sharper test than amplitude dependence.** On the dumbbell, frequency changes with amplitude were 0.3 to 0.7%. The modulation of the axial mode by rocking was up to ±5% of its frequency, phase-locked, and absent from the solid specimen. On the cubic chain, the parabolic form of the coupling identified the nonlinearity as symmetric, in agreement with the higher-order spectra. On the dumbbell, the in-phase linear coupling and the even harmonic identified it as asymmetric.

**How the estimates are read matters.** A network had seemed to miss hardening that it had in fact learned. The tangent linearisation is the right reading for how stiffness changes within a cycle, but not for the frequency of oscillation. The secant reading closed that gap on most cases tried, with one unexplained exception: the axial mode of ID1-LC1 at 20 kHz, read worse by secant (11.9 against 3.0 Hz rms).

**Limits.**

- Along a single decay, change with amplitude cannot be separated from change with time.
- Under random input, coupling to the size of a slow mode's motion is hard to separate from a change in overall level.
- A weak or heavily damped mode is not read. Neither is a mode found at only some levels.
- The slowest mode the ladder can find is set by the record length, since a rung must hold four windows.
- Each network fit reported here is a single training run.
- The blockhead conclusions rest on one test at one level of excitation. A second level would separate the structure from the excitation more firmly.

# Conclusions

CVApy reads time histories, transient or random, single or multiple input, for departures from linearity, and measures them mode by mode.

- **Simulated six-mass chains.** It classified every nonlinearity type correctly. It measured hardening of 0.3 to 1.7% per doubling of modal amplitude in the cubic chain, and found two higher modes that follow the size of the fundamental's motion.
- **Dumbbell ringdowns.** It measured softening of the axial mode (−0.3 to −0.7%) and hardening of the rocking mode (up to +1.1%) in the jointed specimens. It found and measured coupling of up to 60 Hz between the axial and rocking modes, in phase with the rocking motion. The solid specimen showed none of these. Together with an even harmonic that grows in proportion to amplitude, this indicates a smooth joint that is stiffer in compression than in tension.
- **Blockhead shaker test.** The structure is linear in frequency to within 0.2% over a five-fold range of amplitude, with damping falling with amplitude in three modes, a strong harmonic of the 1150 Hz mode, and no coupled pair of modes.

The open items are:

- secant fits over samples chosen by amplitude rather than by time, so that frequency against amplitude can be read directly from a network;
- models that see the hysteresis of a joint, with more reach back in time or with the joint's state supplied;
- the 77 and 78 Hz pair of the blockhead test;
- a second test level for the measured random case.

# Software availability {-}

CVApy is written in Python (NumPy, SciPy, scikit-learn, Matplotlib, PySide6; PyTorch for the network fit). It is written to run on Windows and macOS (it has been tested on macOS), and comes with a user's guide and 94 automated tests. Every figure in this paper was produced by the code, most of them as pages of its interface.

# References {-}

[1] G. Kerschen, K. Worden, A. F. Vakakis, J.-C. Golinval, Past, present and future of nonlinear system identification in structural dynamics, Mechanical Systems and Signal Processing 20 (2006) 505–592.

[2] J.-P. Noël, G. Kerschen, Nonlinear system identification in structural dynamics: 10 more years of progress, Mechanical Systems and Signal Processing 83 (2017) 2–35.

[3] W. E. Larimore, Canonical variate analysis in identification, filtering, and adaptive control, Proceedings of the 29th IEEE Conference on Decision and Control (1990) 596–604.

[4] P. Van Overschee, B. De Moor, Subspace Identification for Linear Systems: Theory, Implementation, Applications, Kluwer Academic Publishers, 1996.

[5] C. L. Nikias, A. P. Petropulu, Higher-Order Spectra Analysis: A Nonlinear Signal Processing Framework, Prentice Hall, 1993.

[6] S. Chen, S. A. Billings, Representations of non-linear systems: the NARMAX model, International Journal of Control 49 (1989) 1013–1032.

[7] M. Feldman, Non-linear system vibration analysis using Hilbert transform—I. Free vibration analysis method 'FREEVIB', Mechanical Systems and Signal Processing 8 (1994) 119–127.

[8] W. D. Iwan, A distributed-element model for hysteresis and its steady-state dynamic response, Journal of Applied Mechanics 33 (1966) 893–900.
