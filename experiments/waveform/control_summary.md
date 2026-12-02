---
title: "Producing a desired transient on a nonlinear system through a network model"
author: "Norman Hunter / Claude"
date: "1 December 2026"
---

# Summary

A network model fitted to a random record of a nonlinear structure can be used to find the drive that produces a desired transient. Tried on a simulated six-mass chain with a cubic spring, the drive found through the network reproduces a strongly nonlinear transient to 2% on the first try and to the noise floor after one or two corrections. Drives found through linear models miss by 30 to 125% at that level, and correcting them from the measured error does not converge.

- **Question:** how hard is it to use the CVApy network models to produce a given transient waveform?
- **Answer:** the method took a few hours to build and worked on the first system tried. The model is the hard part: it must run alone for the whole transient and must have seen the amplitudes the target needs.
- **Bilinear joint:** with the joint 10% softer in tension, linear and network control both work. At 80% linear control fails; network control gives 7% at high level but 24% at a quarter of that level, because the network is accurate only where the training record was loud.
- **Low level cured for the bilinear joint:** a scale-free form of the network, which works on the shape of the response and not its size, gives 3.5% at every level from 0.3× to 4×. It does not help the dead zone.
- **Dead zone:** network control gives 7% at high level, but only when the solver is started from the linear model's drive; from zero it stalls. At low level, where the gap matters most, nothing tried works well.
- **Scope:** simulation only, a cubic spring, a bilinear joint and a dead zone, low noise. No CVApy module is changed; the scripts are in `~/Code/python/CVApy/experiments/waveform`.

# The system

The program that made the r6dof records is not on this machine, so those records could not be given a new drive. A stand-in of the same kind was used.

- Six unit masses in a chain from ground, as in `cva_sim.py`. Modes from 100 to 806 Hz, damping 2% at 300 Hz and in proportion to frequency.
- Force on mass 1, accelerations at all six masses, 2500 Hz. The force is held over each sample.
- The spring between masses 4 and 5 has a hardening cubic term. The cubic force is 10% of the linear force at a stretch of 1e-7.
- The control point is mass 6, on the far side of the cubic spring from the drive.

# The model

- **Training record:** 60 s of random force. The level is redrawn every half second between 0.1 and 1.5, and 15% of the half seconds are silent so that free decays are seen. Noise of 0.5% of each channel's rms is added. Spring stretch: rms 1.0e-7, peak 4.8e-7.
- **Form:** the next sample of all six responses from the last 4 samples of the responses and of the force, and the force now. A linear part by least squares plus a network (3 layers of 128) on what the linear part leaves, then tuned over 10 steps of its own predictions. The next section gives the form in full. This is the unchanged `cva_nn.NarxModel`; the fit took about 7 minutes.
- **Linear models for comparison:** the linear part alone fitted to the same record, and a linear model fitted to a separate 20 s record at a tenth of the level, as a conventional low-level characterisation would give.

| | Linear, same record | Network |
|---|---|---|
| One step ahead | 10.5% | 1.2% |
| Run alone over a whole unseen 0.5 s burst (8 bursts, levels 0.3 to 4) | 36 to 66% | 2 to 9% |

Table: Model error as a share of the response rms.

The second row is the one that matters here. Eight lags gave the same figures as four.

# The form of the network

The model predicts the next sample of the six accelerations from recent samples of the accelerations and of the force. It is a linear model with a network added to it:

$$y(t+1) = A\,x(t) + b + N\big(x(t)\big)$$

**What the model sees.** The vector $x(t)$ holds 29 numbers:

- the six accelerations at each of the last 4 samples, $y(t), y(t-1), y(t-2), y(t-3)$ (24 numbers);
- the force at the sample being predicted, $u(t+1)$, and at the 4 samples before it (5 numbers).

Each of the 29 is scaled to zero mean and unit spread over the training record, and each output by its rms.

**The linear part.** $A$ (6 by 29) and $b$ are fitted by least squares, 180 coefficients. Alone, this is the "linear, same record" model of the comparisons. Its 24 response coefficients per output give 24 poles.

**The network.** $N$ is a plain feed-forward network on the same 29 inputs:

| Layer | Size | Function |
|---|---|---|
| Input | 29 | scaled responses and force |
| Hidden 1 | 128 | tanh |
| Hidden 2 | 128 | tanh |
| Hidden 3 | 128 | tanh |
| Output | 6 | linear |

Table: Layers of the network; 37,638 weights in all.

- It has no memory of its own. All memory is in the 4 lagged samples it is given.
- It is trained on what the linear part leaves over, scaled to unit size, so a small nonlinear part is not lost beside the linear response.
- Its last layer starts at zero, so training starts from the linear model.
- tanh is smooth, so the model has slopes everywhere; these give the local poles in the analysis work and the gradients used here to find the drive.

**Training, in two stages.**

1. *One step ahead.* Mean squared error of the next sample, measured history in. Adam, step size 0.002 falling to zero along a cosine, batches of 1024 samples, 120 passes through the record. A tenth of the record is held back, in 20 short stretches spread along it, and the network kept is the one with the lowest error on those.
2. *Ten steps ahead.* Training continues with the model run 10 samples on its own predictions from points in the measured record, error averaged over the 10 steps, step size 0.0003, 30 passes (the fit's default), gradients clipped. The linear part is not changed. This stage is what makes the model usable run alone.

All arithmetic is in double precision. This is the `NarxModel` class in `cva_nn.py`, unchanged.

**In use for control.** The model is started from rest and each prediction is fed back as the next step's history, for all 1250 samples of the transient. The force history is the only unknown, and the gradient of the error with respect to it is taken back through the 1250 steps.

# Finding the drive

1. The force history over the 0.5 s transient (1250 samples) is the unknown.
2. The model is started from rest and run on its own predictions under that force.
3. The cost is the mean squared error at mass 6 as a share of the desired waveform, plus a small penalty on drive size (1e-4).
4. The force is adjusted by L-BFGS, with the gradient taken back through the whole run. A solve takes about 8 s for a linear model and 16 s for the network.

The same solver is used for every model, so the comparison is between models only.

**Correction from the measured error.** The drive is applied to the chain with 0.5% measurement noise. The next solve asks the model for its own last response plus the measured error, starting from the last drive. The model then only has to give the right change in response for a change in drive. The corrections here are at full gain.

# Results: a target made by the chain

The desired waveform is the chain's own response at mass 6 to a 0.06 s burst of 60 to 800 Hz force, so an exact drive exists and is known. At 1× level the cubic term changes the response at mass 6 by 12%; at 4× by 66%.

| Model used to find the drive | 1× first try | 1× after 3 corrections | 4× first try | 4× after 3 corrections |
|---|---|---|---|---|
| Linear, low-level record | 12% | 0.7% | 125% | diverges |
| Linear, same record | 55% | diverges | 31% | 49% |
| Network | 2.5% | 0.7% | 2.1% | 0.7% |

Table: Error at mass 6 on the chain, as a share of the desired rms.

- The network's result does not depend on level, and after corrections it sits at the noise floor.
- With the network at 4×, the other five masses are within 1.5% of their values under the true drive, and the drive found is within 6% of the true one (14% on the first try).
- The low-level linear model is good where the chain is nearly linear and converges there. At 4× its drive overshoots and each correction makes it worse.
- The linear model from the same record is an average over levels and is right at none of them.

![Desired waveform at mass 6 (black), achieved on the chain (colour) and error (red, shifted down), first try. Left: drive from the low-level linear model. Right: drive from the network. Rows: chain-made target at 1×, at 4×, and a hand-made target.](/Users/nhunterjr/Code/python/CVApy/experiments/waveform/waveform_compare.png){width=6.5in}

![The 4× case with the drives. Third panel: the force that made the desired waveform, and the forces found through the low-level linear model and the network.](/Users/nhunterjr/Code/python/CVApy/experiments/waveform/waveform_cubic_chain.png){width=6.3in}

# Results: a hand-made target

A waveform the chain did not produce: four decaying sines at 90, 160, 310 and 520 Hz at mass 6, starting suddenly at 0.02 s.

| Peak of target | Model | First try | After 1 correction | After 2 corrections |
|---|---|---|---|---|
| Half the 4× target's | Network | 10.2% | 5.8% | 5.6% |
| Half the 4× target's | Linear, low-level | 77% | 136% | 239% |
| Equal to the 4× target's | Network | 22% | 15% | 10% |
| Equal to the 4× target's | Linear, low-level | 89% | diverges | |

Table: Error at mass 6 on the chain for the hand-made target.

- The network model itself matches this target only to 4 to 7%, so part of the error is that the shape is hard to reach from a force on mass 1.
- The drives peak at 13 to 20, against about 5 in the training record, and at full amplitude the spring stretch reaches 5.5e-7, past the 4.8e-7 seen in training. The network is being used outside what it was fitted on, and the result degrades but does not fail.

# A bilinear joint

The same chain with the cubic term removed and the spring between masses 4 and 5 softer in tension than in compression, by 10% and by 80% as in the r6dof records. Same training force, 4 lags, same solver and corrections. A bilinear system behaves the same at every level, so the only linear model is the one fitted to the same record.

**10% softer in tension.** The joint changes the target at mass 6 by 11%. Linear control gives 3.4% on the first try and network control 2.6%; both reach 0.7% after one correction. The network adds little.

**80% softer in tension.** The joint changes the target by 98%.

| Target | Linear, first try | Network, first try | Network, after corrections |
|---|---|---|---|
| Chain-made, 1× level | 138% | 24% | 21 to 23% |
| Chain-made, 4× level | 138% | 7.0% | 4.5 to 5.6% |
| Hand-made, 1× level | 427% | 59% | 55 to 65% |

Table: Error at mass 6 on the chain with the joint 80% softer in tension.

- Linear control fails, and its corrections diverge within two passes.
- The network's result follows how well it runs alone: over a whole unseen burst it is 3 to 4% off at 4× level, 11 to 14% at 1× and 31 to 43% at 0.3×.
- The chain scales exactly with level and the network does not. Training counts errors in absolute terms, so the loud stretches of the record dominate.
- Counting errors as a share of the local level in training evens this out but does not cure it: run alone 19% at 0.3×, 9% at 1× and 7 to 9% at 4×. Control at 1×: 21% falling to 19%. At 4×: 29% falling to 19%, worse than the 7% without it.
- At 4×, a solve started from the linear model's drive reached the same 5% with a quite different drive. The drive for a given waveform is not unique here.

![Bilinear chain: desired waveform at mass 6 (black), achieved (colour) and error (red, shifted down), first try. Left: linear control. Right: network control.](/Users/nhunterjr/Code/python/CVApy/experiments/waveform/waveform_bilinear.png){width=6.5in}

# A dead zone

The spring between masses 4 and 5 gives no force while its stretch is within ±5e-8, and acts on the excess beyond that; the damper across the joint stays. The joint is inside the gap 35% of the time in the training record. The gap changes the target at mass 6 by 88% at 1× level and 36% at 4×, so this nonlinearity is strongest at low level.

| Target | Linear, low-level record | Linear, same record | Network, solver from zero | Network, solver from the linear drive |
|---|---|---|---|---|
| Chain-made, 1× | 7 times the target | 70% | 39% | 47% |
| Chain-made, 4× | 7 times the target | 19% | 32% | 7.1% |
| Hand-made | 10 times the target | 37% | 94% | 20% |

Table: Error at mass 6 on the chain with a dead zone, first try.

After three corrections the network started from the linear drive gives 34%, 5.4% and 18%; the linear model from the same record 67%, 16% and 41%.

- **The solver can stall.** Started from zero drive it stops well short of the target in the model itself (31% at 4×), and the chain then does what the model predicted. Started from the linear model's drive it reaches 3% in the model and 7% on the chain. With a gap, a small drive hardly moves mass 6, so there is little to guide the solver from zero.
- **Low level is out of reach.** Run alone the network is 21 to 25% off at 1× and 45 to 49% at 0.3×, against 7 to 10% at 4×. This is the weakness seen on the bilinear joint.
- **A low-level linear model is useless here.** Inside the gap mass 6 is nearly disconnected, so that model calls for an enormous drive.
- **The same-record linear model is a fair first guess at high level** (19%), and the network improves on it by a factor of about three.

![Chain with a dead zone: desired waveform at mass 6 (black), achieved (colour) and error (red, shifted down), first try. Left: linear control. Middle: network control, solver from zero. Right: network control, solver from the linear drive.](/Users/nhunterjr/Code/python/CVApy/experiments/waveform/waveform_deadzone.png){width=6.5in}

# Making the network accurate at low level

**Cause.** The network sees its inputs on one fixed scale, set by the whole record, and training counts errors in absolute terms. Only the loud stretches are fitted well. For the bilinear joint the kink at zero stretch is also rounded off over a width that matters only at low level.

**The scale-free form.** What the network sees is divided by its own rms size $s$, and its output is multiplied back by $s$:

$$y(t+1) = A\,x + b + s\,N\big(x/s,\ \log s\big)$$

The network then works on the shape of the recent history. It may be told the size, $\log s$, or not. Not told, it behaves the same at every level by construction, which is exact for a joint that is only softer one way than the other and wrong for a gap or a cubic spring. This is now an option in the CVApy network fit (`scale_free`, `level_input`), off by default.

| 80% softer in tension | 0.1× | 0.3× | 1× | 4× |
|---|---|---|---|---|
| Run alone: network as first trained | not run | 31 to 43% | 11 to 14% | 3 to 4% |
| Run alone: scale-free, told the level | 24 to 30% | 12 to 13% | 8 to 10% | 4 to 5% |
| Run alone: scale-free, not told the level | 5 to 7% | 4% | 3 to 4% | 4 to 5% |
| Control, first try: linear | not run | 138% | 138% | 138% |
| Control, first try: network as first trained | not run | not run | 24% | 7.0% |
| Control, first try: scale-free, told the level | not run | 27% | 8.8% | 3.9% |
| Control, first try: scale-free, not told the level | not run | 3.5% | 3.4% | 3.5% |

Table: Chain with the joint 80% softer in tension. Model error run alone over unseen bursts, and error at mass 6 in control of a chain-made target, at four levels.

- Not told the level, the network is 4 to 7% off run alone at every level from 0.1× to 4×, and control gives 3.5% on the first try at every level (2% after two corrections at 1× and 4×).
- Told the level, it is better than the plain network but still worse at low level.
- Counting errors as a share of the local level, on top of this form, made every variant worse on these runs.
- On the dead zone there is no real gain (control 39% at 1× and 7.9% at 4×; over 100% at 0.3×, where the response barely crosses the gap). Low level on the dead zone is still open.

![Joint 80% softer in tension: desired waveform at mass 6 (black), achieved (colour) and error (red, shifted down), first try, at three levels. Left: linear control. Middle: network as first trained. Right: scale-free network not told the level.](/Users/nhunterjr/Code/python/CVApy/experiments/waveform/waveform_bilinear_scalefree.png){width=6.5in}

**On the dumbbell records.** The same three forms were fitted to the measured ringdowns (rocking mode, 12 records). The scale-free forms read the rocking frequency and damping better (median frequency error 0.31 Hz plain, 0.19 told the level, 0.17 not told; damping error 0.14, 0.09, 0.09% of critical), but run alone they are no better: the whole-record free run is 0.35 plain, 0.40 and 0.39 scale-free, and the linear model's 0.26 is the best. So the model that runs alone, which control needs, is still missing on those records. Details are in the dumbbell report.

**A joint like the dumbbell's.** The measured joint is bilinear in kind but on a smooth curve, with hysteretic damping (N. Hunter). On a simulated joint of that kind the result reverses. The simulated joint: the stiffness passes smoothly from its compression value to 80% less in tension over a stretch of 1e-7 (the rms stretch in training is 2e-7), so it is nearly linear at low level and nearly bilinear at high level. Hysteresis is 8 springs with sliders in parallel (an Iwan model), together 30% of the joint stiffness, giving way at stretches from 1e-8 to 4e-7.

| Run alone, error over 0.5 s | 0.1× | 0.3× | 1× | 4× |
|---|---|---|---|---|
| Smooth joint: linear model, same record | 22 to 24% | 22 to 23% | 24% | 28 to 33% |
| Smooth joint: plain network | 1 to 3% | 1 to 3% | 1 to 2% | 2 to 3% |
| Smooth joint: scale-free, told the level | 12 to 18% | 9 to 14% | 5 to 9% | 3% |
| Smooth joint: scale-free, not told | 29 to 38% | 27 to 36% | 20 to 29% | 10% |
| With hysteresis: linear model, same record | 41 to 42% | 35% | 25 to 27% | 28 to 30% |
| With hysteresis: plain network | 15 to 16% | 9% | 4 to 5% | 2 to 3% |
| With hysteresis: scale-free, told the level | 14 to 19% | 8 to 12% | 5 to 7% | 3 to 4% |
| With hysteresis: scale-free, not told | 46 to 51% | 38 to 42% | 25 to 27% | 14 to 15% |

| Control, error at mass 6, first try (after two corrections) | 0.3× | 1× | 4× |
|---|---|---|---|
| Smooth joint: linear, same record | 78% | 73% | 64% |
| Smooth joint: plain network | 2.4% (0.6%) | 2.4% (0.6%) | 2.1% (0.6%) |
| Smooth joint: scale-free, told the level | 25% (35%) | 16% (13%) | 4.5% (0.9%) |
| Smooth joint: scale-free, not told | 97% (diverges) | 60% (diverges) | 21% (27%) |
| With hysteresis: linear, same record | 71% | 54% | 43% |
| With hysteresis: plain network | 10% (2.7%) | 5.2% (1.0%) | 3.3% (0.8%) |
| With hysteresis: scale-free, told the level | 19% (20%) | 8.0% (4.6%) | 7.0% (2.8%) |
| With hysteresis: scale-free, not told | 74% (diverges) | 51% (diverges) | 24% (11%) |

- On a smooth joint the plain network is the best form at every level, and the form not told the level is the worst, worse than the linear model at low level. That is the reverse of the sharp bilinear joint.
- The plain network has no low-level problem here, because the smooth joint is nearly linear at low level and the linear part carries it.
- Hysteresis brings a low-level error back (15% run alone at 0.1×, 10% control at 0.3× on the first try). With 4 lags the model sees 1.6 ms, far less than a cycle of the lowest mode (10 ms), so it cannot see where the motion last turned.
- One training run per form and one target per level.

![Error run alone by level, three forms of the network. Left: smooth joint. Right: the same with hysteresis.](/Users/nhunterjr/Code/python/CVApy/experiments/waveform/waveform_smooth_joint.png){width=6.5in}

The scale-free form not told the level is therefore a tool for sharp, level-free nonlinearities only. On the dumbbell records the second harmonic of the rocking mode falls roughly in proportion to the amplitude, which confirms the smooth curve there.

# The three cases together

| Nonlinearity | Network control, best first try | Where it fails |
|---|---|---|
| Cubic spring | 2% | Outside the trained range |
| Bilinear, 80% softer in tension | 3.5% at every level, scale-free form (7% at high level as first trained) | Not found in the range tried |
| Dead zone | 7% at high level, solver started from the linear drive | Low level (39 to 47%) |

# Cautions

- Three nonlinearities without memory, 0.5% noise, and a training record that covered the amplitude range. A joint with hysteresis or impacts will be harder to model.
- The solver finds a nearby answer, not the best one. On the dead zone its result depended on the starting drive.
- On the strong bilinear joint and the dead zone the network is accurate only near the top of the trained levels. A target should be checked against the model run alone at that level before a drive is trusted.
- One training run and one target per case.
- The corrections were at full gain. A reduced gain, as a controller would use, might keep the linear models from diverging, so the comparison after corrections is harsh on them. The first-try figures do not depend on this.
- The chain-made target is reachable by construction. The hand-made target shows what happens when it may not be.
- The simulator overflows at stretches well past the trained range; that is how the linear runs at 4× ended.
- All six responses were given to the model. With fewer measured responses the model would need more lags.

# What a test on hardware would need

- **Records with a measured drive** covering the amplitude range of the target, at changing level and with some decays. Hammer taps and responses-only field records will not do.
- **A model that runs alone** for the length of the transient. This is the check to make before any drive is computed. On the dumbbell ringdowns no setting yet gives that.
- **Limits on the drive**, in level and bandwidth, so the solver cannot leave the range the model was fitted on. A check of the predicted responses against the training range would serve.
- **Corrections at reduced gain**, and a rule for stopping when the error stops falling.

# Next steps

- The solver started from the linear drive as a matter of course, or from several starts.
- A network that is accurate at low level on the dead zone.
- More noise, fewer measured responses, and a shorter training record.
- Reduced-gain corrections, for a fair comparison with the linear models.
- Several control points with several drives.
- If these hold, a module in CVApy and a trial on shaker data.

Scripts: `wf_sim.py` (chain), `wf_fit.py` (models), `wf_inv.py` (drive and corrections), `wf_syn.py` and `wf_syn_half.py` (hand-made target), `wf_bilin.py`, `wf_bilin2.py`, `wf_bilin3.py` (bilinear joint), `wf_dead.py`, `wf_dead2.py` (dead zone), `wf_low.py`, `wf_hom.py` (scale-free form), `wf_plot.py`, `wf_plot2.py`, `wf_plot_bl.py`, `wf_plot_dead.py`, `wf_plot_low.py`. Log: `2026-11-24-cvapy-nonlinearity-analysis.md`, section dated Tue 12-01.
