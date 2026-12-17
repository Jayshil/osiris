# User guide

osiris fits light curves and radial velocities with JAX: models, likelihoods and
samplers are compiled, differentiable and run on CPUs or GPUs. Its front end follows
[juliet](https://juliet.readthedocs.io): data are dicts keyed by instrument, priors use
juliet's parameter names, and a fit is two calls, `osiris.load(...)` and
`dataset.fit(...)`.

The guide explains each topic in full. For worked examples with their outputs, see the
{doc}`/tutorials/index`; each tutorial is also a script in
[`examples/`](https://github.com/Jayshil/osiris/tree/main/examples) that runs on
synthetic data in a few minutes on a laptop.

## The shape of a fit

```python
import osiris

dataset = osiris.load(priors=priors, t_lc=times, y_lc=fluxes, yerr_lc=errors,
                      out_folder='my_fit')
results = dataset.fit(sampler='blackjax-nuts')

results.summary()                         # table of parameters (also saved)
results.values('p_p1')                    # posterior draws of one parameter
model = results.lc.evaluate('TESS')       # juliet's evaluate
results.plots().full_model_lc()           # figures

results = osiris.fit.load('my_fit')       # later, without the dataset
```

Four samplers: `'blackjax-nuts'` (the default) and `'numpyro-nuts'` (the No-U-Turn
sampler: gradients, fast, no evidence), and `'blackjax-nss'` (nested slice sampling) and
`'blackjax-smc'` (sequential Monte Carlo), which give the evidence $\ln Z$. See
{doc}`07_samplers_evidence`.

## Contents

**Foundations**

- {doc}`data_and_priors`: data, files, instrument names, prior distributions, shared
  parameters, groups, missing priors and model options.
- {doc}`model`: how osiris builds the model of each instrument, and the likelihood.

**Models**

- {doc}`01_transits`: transit parameters, limb-darkening laws, systematics.
- {doc}`02_radial_velocities`: Keplerians, offsets, jitters and trends.
- {doc}`03_joint_fits`: one orbit for transits and radial velocities.
- {doc}`04_gps`: Gaussian processes, every kernel, shared hyperparameters.
- {doc}`05_eclipses_phase_curves`: eclipses, sinusoidal, Cowan & Agol, Lambertian, kelp
  and Hu et al. (2015) phase curves, ramps.
- {doc}`06_eclipse_maps`: pixel maps and eigenmaps.
- {doc}`10_ttvs_and_functions`: transit-timing variations, non-linear functions and
  extra likelihood terms of your own.
- {doc}`forward_models`: the model with every parameter fixed, at times you choose;
  simulated data (GP draws, white noise) for injection-recovery tests.

**Fitting and results**

- {doc}`results`: convergence, tables, models, plots and reloading.
- {doc}`07_samplers_evidence`: the samplers, their options, and model comparison.
- {doc}`08_checkpoints`: output folders, fingerprints, checkpoints and resuming.
- {doc}`09_gpu`: GPUs, speed, and many fits at once.

**Reference**

- {doc}`parameters`: every parameter name.
- {doc}`troubleshooting`: common errors and warnings, and what to do about them.
- {doc}`/juliet`: what is the same as juliet, what differs, and what osiris does not
  have.

```{toctree}
:hidden:
:caption: Foundations

data_and_priors
model
```

```{toctree}
:hidden:
:caption: Models

01_transits
02_radial_velocities
03_joint_fits
04_gps
05_eclipses_phase_curves
06_eclipse_maps
10_ttvs_and_functions
forward_models
```

```{toctree}
:hidden:
:caption: Fitting and results

results
07_samplers_evidence
08_checkpoints
09_gpu
```

```{toctree}
:hidden:
:caption: Reference

parameters
troubleshooting
```
