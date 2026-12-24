# Working with results

`dataset.fit(...)` returns an {class}`osiris.fit`: the posterior draws, the models and
the methods to look at them. The same object comes back from
`osiris.fit.load(out_folder)` in a later session.

## Did it converge?

```python
print(results.report())      # one paragraph, with warnings
results.diagnostics()        # per parameter: R-hat, bulk and tail ESS
```

```text
blackjax-nuts: 2 chains x 1000 draws in 42.2 s; max R-hat 1.0057, min ESS bulk 517 / tail 544;
0 divergences; acceptance 0.91; 29 steps per draw
```

What to look for, and what to do about it:

| warning | meaning | what to try |
| --- | --- | --- |
| R-hat ≥ 1.01 | the chains disagree: not converged, or in different modes | more `nwarmup` and `nsamples`; check for several modes (e.g. eclipse-time aliases) |
| ESS < 400 | too few independent draws for reliable tails | more `nsamples`: `extend=True` continues the run ({ref}`more-draws`); or more `nchains` in a new run |
| divergences | the step size cannot follow the posterior somewhere (a funnel, a hard edge). The warning gives them per chain and names the parameters at whose posterior edges they sit (`results.results.divergence_edges()`): often one the data do not constrain, e.g. a jitter far below the errors on a log-uniform prior (flat in log down to the prior's floor, then falling steeply) | change that prior (for the jitter: uniform from 0, or fixed) or reparametrise; a higher `target_accept` than the one used (0.95, then 0.99) |
| many draws at `max_tree_depth` | very long trajectories: badly scaled or multimodal posterior | check the priors; reparametrise |

See also {doc}`troubleshooting`.

## Parameters

```python
results.summary()             # astropy Table: name, median, err_plus, err_minus, kind
results.values('b_p1')        # posterior draws (or the fixed value) of one parameter
results.posteriors            # juliet's dict: {'posterior_samples': {name: draws, 'loglike': ...}}
```

`summary()` has a row per fitted parameter (median and 68% interval), per fixed
parameter, and derived rows (kind `derived`):

- transit depth `depth_p1_ppm`, inclination `inc_p1`, a/R* from `rho`, eccentricity and
  omega from their other parametrisations;
- eclipse depths in ppm (`fp_p1_MIRI_ppm`);
- phase-curve quantities: dayside and nightside flux, maximum, minimum, amplitude, and the
  offsets of maximum and minimum, and the albedos of the physical models (for kelp's
  thermal emission the Bond albedo and heat redistribution efficiency;
  {doc}`05_eclipses_phase_curves`);
- map quantities: hot-spot position, dayside and nightside flux ({doc}`06_eclipse_maps`);
- transit times of TTV fits ({doc}`10_ttvs_and_functions`).

It is saved as `summary.ecsv` in the output folder (`summary(save=False)` does not save),
and the posterior draws of its derived rows as `derived_samples.npz`, in the summary's
units:

```python
d = np.load('my_fit/derived_samples.npz')
depth = d['depth_p1_ppm']                     # one value per posterior draw
post = results.posteriors['posterior_samples']
b = post['b_p1']                              # the same draws, in the same order
fday = d['fday_p1_MIRI_ppm']                  # physical phase curves and maps: a subset of the draws,
b_fday = b[d['index__fday_p1_MIRI_ppm']]      # at the positions index__<name>
```

A quantity without an `index__<name>` has one value per posterior draw, in the order of
`results.posteriors['posterior_samples']`. Physical phase curves use 4000 draws and maps
use 2000; when the fit has more draws than that, the file also stores `index__<name>`.
`results.derived_samples()` returns the same dict without reading the file;
`results.derived_samples(nsamples=500)` computes the phase curves and maps on the same
500 draws.

`results.plots().plot_corner(derived=True)` adds the derived quantities to the corner
plot, after the fitted parameters. When the fit has physical phase curves or maps, every
panel shows the plots' `N` draws, so all parameters come from the same draws.
The evidence of a nested-sampling or SMC fit is in `results.results.lnZ` and
`results.results.lnZerr`, and in `results.posteriors`.

## Noise and residuals

```python
results.noise()               # per light curve: point-to-point scatter, errors, jitter, red-noise beta
results.residuals('TESS')     # dict: t, y, err, model, resid, index (sorted in time)
results.rv_noise()            # per RV instrument: offset, rms, errors, jitter, reduced chi2
results.rv_residuals('HARPS')
```

The red-noise factor $\beta$ of `noise()` compares the scatter of binned residuals with
what white noise would give, for several bin sizes; 1 means white noise.
`residuals(..., components=True)` adds the planet model alone and the detrended data.

## Models

`results.lc.evaluate` and `results.rv.evaluate` take juliet's arguments and return
juliet's outputs, `[samples], median | (median, upper, lower), [components]`:

```python
model = results.lc.evaluate('TESS')                                   # median model at the data
model, up, lo = results.lc.evaluate('TESS', return_err=True, alpha=0.68)
model, comps = results.lc.evaluate('TESS', return_components=True)
samples, model = results.lc.evaluate('TESS', return_samples=True, nsamples=200)
model = results.rv.evaluate('HARPS', t=t_grid)                        # new times
```

At new times, instruments with a linear model need `LMregressors`, with a GP
`GPregressors`, and with a function of another regressor than the time
`NLregressors`. Models at the data come in the fitted order (an instrument with a 1D GP
regressor is sorted by it; `dataset.index_lc[inst]` gives the input positions). The
draws are the same on every call.

`parameter_values={name: value or draws}` evaluates the model for other parameters:

```python
model = results.lc.evaluate('TESS', parameter_values={'p_p1': 0.1, 'b_p1': 0.3, ...})
```

Phase curves and maps have their own:

```python
pc = results.phase_curve_samples('p1', 'MIRI')   # phase grid, planet flux per draw, quantities
mp = results.planet_map()                        # osiris.maps.MapPosterior
```

## Plots

`results.plots(N=1000)` returns an {class}`osiris.plots.Plots` whose figures share the
models of `N` posterior draws, computed once.

| method | figure |
| --- | --- |
| `full_model_lc` | each light curve with its full model and residuals |
| `phase_folded_lc` | detrended light curves folded on a planet's orbit: transit, eclipse and phase-curve panels |
| `plot_fake_allan_deviation` | rms of the residuals against bin size |
| `plot_gp`, `compute_gp_model` | the GP against its regressor; its prediction |
| `plot_rv` | RV time series and every planet's folded orbit |
| `full_model_rv` | each RV instrument with its full model and residuals |
| `phase_folded_rv` | each planet's Keplerian, everything else removed |
| `plot_corner` | corner plot (needs `corner`); `derived=True` adds the derived quantities of `summary()` |
| `plot_map`, `plot_map_summary`, `plot_disk`, `plot_hotspot`, `plot_lon_profile`, `plot_eclipse_signal` | planet maps; `plot_map` and `plot_map_summary` also show the temperature map of a kelp thermal phase curve |

Every method returns its figures and axes, for you to adjust, and takes `save=True` to
write PNG files (200 dpi) into the output folder. The figures are ordinary Matplotlib
figures, drawn with osiris's style whatever your Matplotlib settings.

To give your own figures the same look, apply the style and use the colours of the fit
plots:

```python
from osiris.style import DATA, MODEL, BAND, use_style

use_style()                                   # osiris's rcParams for all later figures
fig, ax = plt.subplots()
ax.plot(t, y, '.', color=DATA)                # data points
ax.fill_between(t, lo, up, color=BAND, alpha=0.5)
ax.plot(t, model, color=MODEL, lw=2)          # model
```

After `use_style()`, `'C0'` ... `'C7'` are osiris's colour-blind-friendly palette
(`osiris.style.PALETTE`). In Jupyter, `%config InlineBackend.figure_format = 'retina'`
shows the figures at twice the resolution.

## Model comparison

```python
mc = results.model_comparison()
mc['bic'], mc['aic'], mc['lnl_max']
mc['lnZ_is'], mc['is_lnZerr'], mc['is_pareto_k']
```

See {doc}`07_samplers_evidence`.

## Reloading

```python
results = osiris.fit.load('my_fit')
```

needs only the folder ({doc}`08_checkpoints` lists its files). A fit with functions of
your own needs them again, as only their source is stored:

```python
results = osiris.fit.load('my_fit', non_linear_functions={'TESS': my_function},
                          extra_loglikelihood=my_term)
```

## Lower level

`results.results` is the {class}`~osiris.results.JaxResults` with the chains (before
any thinning or rejection), sampler statistics and settings; `results.model` the
{class}`~osiris.models.model.JaxModel`, whose `log_likelihood` and `log_density` are
JAX functions you can call, differentiate and compile yourself.
