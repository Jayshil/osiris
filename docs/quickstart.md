# Quickstart

This page shows the shape of every osiris fit on one transit light curve. The
{doc}`tutorials/01_transit` tutorial runs a fuller version, with its outputs and figures.

## 1. Data

Light curves are dicts keyed by instrument name: times (BJD, days), relative fluxes
(normalised to about 1 out of transit) and their errors.

```python
import numpy as np
import osiris

t, f, e = np.loadtxt('tess_lc.txt', unpack=True)        # your data
times, fluxes, errors = {'TESS': t}, {'TESS': f}, {'TESS': e}
```

Radial velocities work the same way, with `t_rv`, `y_rv` and `yerr_rv`
({doc}`user_guide/02_radial_velocities`).

## 2. Priors

A dict from juliet's parameter names to `(distribution, hyperparameters)`. Planet
parameters end in `_p1` (`_p2`, ... for more planets); instrument parameters end in the
instrument's name.

```python
priors = {
    'P_p1': ('normal', [3.21, 0.01]),           # period (days)
    't0_p1': ('normal', [2460000.3, 0.01]),     # time of transit centre (BJD)
    'p_p1': ('uniform', [0.05, 0.2]),           # radius ratio Rp/R*
    'b_p1': ('uniform', [0., 1.]),              # impact parameter
    'a_p1': ('uniform', [3., 20.]),             # a/R*
    'ecc_p1': ('fixed', 0.),
    'omega_p1': ('fixed', 90.),
    'q1_TESS': ('uniform', [0., 1.]),           # limb darkening (Kipping 2013)
    'q2_TESS': ('uniform', [0., 1.]),
}
```

## 3. Load, and fill in missing priors

osiris adds no priors of its own. `osiris.load` checks that every parameter of the
model has one, and lists all missing ones at once, with suggestions where a broad
default exists (dilution, flux offset, jitter, ...):

```python
try:
    dataset = osiris.load(priors=priors, t_lc=times, y_lc=fluxes, yerr_lc=errors)
except osiris.MissingPriorError as err:
    print(err)                        # what is missing, why, and a suggestion
    priors.update(err.suggested)      # check the suggestions, then take them

dataset = osiris.load(priors=priors, t_lc=times, y_lc=fluxes, yerr_lc=errors,
                      out_folder='my_fit')
```

With `out_folder`, the inputs, posterior draws and tables are saved there.

## 4. Fit

```python
results = dataset.fit(sampler='blackjax-nuts')
print(results.report())               # R-hat, effective sample sizes, divergences
```

The No-U-Turn sampler starts at the posterior maximum and samples in coordinates
whitened there; the defaults (4 chains of 1000 draws after 1000 warmup steps) are usually
enough. For the Bayesian evidence use `sampler='blackjax-nss'` (nested sampling) or
`'blackjax-smc'` ({doc}`user_guide/07_samplers_evidence`).

Calling `fit` again on the same folder loads the results instead of sampling.

## 5. Results

```python
results.summary()                     # astropy Table: medians, 68% intervals, derived rows
results.values('p_p1')                # posterior draws of one parameter
results.posteriors                    # juliet's dict: {'posterior_samples': {...}}
results.noise()                       # residual scatter and red-noise factors
```

Models, with juliet's `evaluate`:

```python
model = results.lc.evaluate('TESS')                                   # at the data
model, upper, lower = results.lc.evaluate('TESS', return_err=True)    # with a 68% band
tt = np.linspace(t.min(), t.max(), 5000)
transit = results.lc.evaluate('TESS', t=tt, evaluate_transit=True)    # planet only, new times
```

Figures:

```python
plots = results.plots()
plots.full_model_lc(save=True)        # data, model and residuals per instrument
plots.phase_folded_lc()               # detrended and folded
plots.plot_corner()                   # needs the corner package
```

## 6. Later

```python
results = osiris.fit.load('my_fit')   # no dataset object needed
```

## Where next

- The {doc}`tutorials/index` work through transits, radial velocities, joint fits, GPs,
  eclipses and phase curves, eclipse maps, model comparison, TTVs and many fits at
  once.
- The {doc}`user_guide/index` explains each topic in full.
- Coming from juliet? {doc}`juliet` lists what is the same and what differs.
