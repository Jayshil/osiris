# 1. Transits

Script: [`examples/01_transit.py`](../../examples/01_transit.py), a transit seen by a
space telescope (two transits) and from the ground (one transit with an airmass
trend).

## Data

Light curves are dicts keyed by instrument name: times (BJD, days), relative
fluxes (normalised to about 1) and their errors.

```python
times = {'TESS': t_tess, 'GB': t_gb}
fluxes = {'TESS': y_tess, 'GB': y_gb}
errors = {'TESS': e_tess, 'GB': e_gb}
```

Instrument names are letters and digits, starting with a letter (osiris splits
parameter names on `_`, as juliet). Files in juliet's formats work too:
`lcfilename=`, `priorfile=`, `LMlceparamfile=`, ... or `input_folder=` (a folder
of an earlier osiris or juliet fit).

## Priors

A dict from juliet parameter names to `(distribution, hyperparameters)`;
juliet's own dicts (`{'distribution': ..., 'hyperparameters': ...}`) and
juliet prior files also work.

| distribution | hyperparameters | |
| --- | --- | --- |
| `uniform` | `a, b` | uniform on (a, b) |
| `loguniform` (`jeffreys`) | `a, b` | log-uniform on (a, b) |
| `normal` | `mu, sigma` | |
| `truncatednormal` | `mu, sigma, a, b` | normal truncated to (a, b) |
| `beta` | `a, b` | on (0, 1) |
| `exponential` | `a` | gamma with shape `a` (as juliet) |
| `modjeffreys` | `turn, hi` | density 1 / (x + turn) on (0, hi) |
| `lognormal` | `mean, sd` | log-normal with this mean and sd of x (not in juliet) |
| `fixed` | `value` | not sampled |

The parameters of a transit (planet `p1`; `p2`, `p3`, ... for more planets):

| name | meaning |
| --- | --- |
| `P_p1`, `t0_p1` | period (days), time of transit centre |
| `p_p1` | radius ratio, one for all instruments; `p_p1_TESS` for one instrument |
| `b_p1` | impact parameter |
| `a_p1` or `rho` | a/R*, or the stellar density (kg/m³) for every planet |
| `ecc_p1`, `omega_p1` | eccentricity, argument of periastron (degrees); or `ecosomega_p1`, `esinomega_p1`; or `secosomega_p1`, `sesinomega_p1` |
| `r1_p1`, `r2_p1` | instead of `b` and `p`: Espinoza (2018); options `pl`, `pu` of `fit` |
| `q1_TESS`, `q2_TESS` | limb darkening (Kipping 2013); `u1`, `u2` for the coefficients themselves; `q1_TESS_GB` shares one between instruments |
| `mdilution_TESS` | dilution (fixed to 1: none) |
| `mflux_TESS` | flux offset |
| `sigma_w_TESS` | jitter added to the errors, in ppm |
| `theta0_GB`, `theta1_GB`, ... | coefficients of the linear regressors |

The limb-darkening law is `ld_laws='quadratic'` (default) for all, or juliet's
`'TESS-quadratic,GB-squareroot'`, or `{'TESS': 'power-2'}`. Laws: linear,
quadratic, squareroot, logarithmic, exponential, power-2, nonlinear (`c1`...`c4`).

## Missing priors

osiris checks the priors when you load the data, and reports every missing one
at once, with the reason and a suggestion where there is a sensible default
(dilution, flux offset, jitter, linear coefficients, GP hyperparameters, ramps):

```python
try:
    dataset = osiris.load(priors=priors, t_lc=times, y_lc=fluxes, yerr_lc=errors)
except osiris.MissingPriorError as err:
    print(err)                         # the list, with the suggestions
    priors.update(err.suggested)       # take the suggestions
```

Priors of instruments that are not in the data give a warning: a typo in an
instrument name does not go unnoticed.

## Systematics

- **Linear models**: `linear_regressors_lc={'GB': X}` (`X` of shape `(n,)` or
  `(n, k)`) adds `theta0_GB ... theta{k-1}_GB * X`. `standardise_lm=True`
  standardises each regressor (mean 0, sd 1), which helps the samplers when the
  regressors have very different scales.
- **Exponential ramps**: priors `rampamp_GB` and `ramptau_GB` (days) switch on a
  multiplicative `1 + A exp(-(t - t_first) / tau)`; `rampamp1_`, `ramptau1_`,
  `rampamp2_`, ... for several terms ([chapter 5](05_eclipses_phase_curves.md)).
- **GPs**: [chapter 4](04_gps.md).
- **Functions of your own**: `non_linear_functions` ([chapter 10](10_ttvs_and_functions.md)).
- **Supersampling** of long exposures: `lc_instrument_supersamp=['K2'],
  lc_n_supersamp=[20], lc_exptime_supersamp=[0.0204]` (as juliet).

Groups shorten shared names: `groups={'TESS': ['S14', 'S41']}` lets `q1_TESS`
stand for `q1_S14_S41`, and per-instrument options given for `'TESS'` go to
both.

## The fit

```python
dataset = osiris.load(priors=priors, t_lc=times, y_lc=fluxes, yerr_lc=errors,
                      linear_regressors_lc={'GB': airmass}, out_folder='fit_01')
results = dataset.fit(sampler='blackjax-nuts', nchains=2, nwarmup=500, nsamples=500)
```

NUTS starts from the posterior maximum (found with L-BFGS from several starts)
and samples in coordinates whitened by the Laplace approximation there, so the
defaults (`nchains=4`, `nwarmup=1000`, `nsamples=1000`) are usually more than
enough. With `out_folder`, the inputs, the draws and the tables are saved; the
same call again loads the results instead of sampling ([chapter 8](08_checkpoints.md)).

## Results

```python
results.summary()           # astropy Table: name, median, err_plus, err_minus, kind
results.values('b_p1')      # samples (or the fixed value)
results.posteriors          # juliet's dict: {'posterior_samples': {...}}
results.report()            # R-hat, effective sample sizes, divergences
results.diagnostics()       # the same per parameter
results.noise()             # residual scatter, jitter, red-noise factors per instrument
results.residuals('TESS')   # data, model and residuals, sorted in time
```

The summary also has derived rows: transit depth, a/R* from `rho`, the
inclination, eccentricity and omega from other parametrisations, eclipse
depths in ppm and phase-curve quantities.

## Models

`results.lc.evaluate` takes juliet's arguments:

```python
model = results.lc.evaluate('TESS')                                 # median full model at the data
model, up, lo = results.lc.evaluate('TESS', return_err=True)        # 68% band
model, comps = results.lc.evaluate('TESS', return_components=True)  # planets, lm, gp, ...
transit = results.lc.evaluate('TESS', t=t_new, evaluate_transit=True)  # planet only, new times
model = results.lc.evaluate('GB', t=t_new, LMregressors=X_new)       # systematics need their regressors
samples, model = results.lc.evaluate('TESS', return_samples=True, nsamples=200)
```

`parameter_values={name: value}` evaluates other values than the posterior.

## Plots

```python
plots = results.plots()                 # models of 1000 posterior draws, computed once
plots.full_model_lc(save=True)          # data, model, residuals per instrument
plots.phase_folded_lc()                 # detrended and folded; transit, eclipse, phase curve
plots.plot_fake_allan_deviation()       # residual rms against bin size
plots.plot_corner()                     # needs the corner package
```

## Reloading

```python
results = osiris.fit.load('fit_01')
```

needs only the folder. A fit with functions of your own needs them again
(`osiris.fit.load('fit', non_linear_functions={...})`): only their source is
stored, to warn when a function differs from the fitted one.
