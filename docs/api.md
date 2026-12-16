# API reference

Generated from the docstrings of osiris 0.1.0.dev0 by `docs/make_api.py`.
See the [user guide](guide/README.md) for how the pieces fit together.

## Inputs

### `osiris.load(priors=None, input_folder=None, t_lc=None, y_lc=None, yerr_lc=None, t_rv=None, y_rv=None, yerr_rv=None, GP_regressors_lc=None, linear_regressors_lc=None, GP_regressors_rv=None, linear_regressors_rv=None, out_folder=None, lcfilename=None, rvfilename=None, GPlceparamfile=None, GPrveparamfile=None, LMlceparamfile=None, LMrveparamfile=None, ld_laws='quadratic', priorfile=None, lc_instrument_supersamp=None, lc_n_supersamp=None, lc_exptime_supersamp=None, verbose=False, non_linear_functions=None, groups=None, planet_map=None, standardise_lm=False, extra_loglikelihood=None, filters=None, **kwargs)`

```text
Data, regressors, priors and model settings of a fit (``juliet.load``).

Parameters
----------
priors : dict or str
    ``{name: (distribution, hyperparameters)}`` (or juliet's dict form), or
    the path of a juliet prior file. Every prior the model needs must be
    given; names follow juliet (``P_p1``, ``p_p1_TESS``, ``q1_TESS``,
    ``sigma_w_TESS``, ``mu_HARPS``, ...).
t_lc, y_lc, yerr_lc : dict
    Light curves, ``{instrument: array}``: times, relative fluxes and errors.
t_rv, y_rv, yerr_rv : dict
    Radial velocities, ``{instrument: array}``.
linear_regressors_lc : dict
    ``{instrument: (n,) or (n, k) array}``: regressors of the linear model
    ``sum_i theta<i>_<inst> x_i``.
GP_regressors_lc : dict
    ``{instrument: array}``: GP inputs, 1D (celerite kernels) or ``(n, k)``
    (george kernels). The names of the ``GP_`` priors choose the kernel.
linear_regressors_rv, GP_regressors_rv : dict
    The same for radial velocities: ``theta<i>_<inst>`` coefficients (in the units
    of the RVs) and a GP per instrument (``GP_sigma_HARPS``, ...; hyperparameters
    shared by several instruments are named after all of them, e.g.
    ``GP_rho_HARPS_ESPRESSO``). The GP amplitudes of the george kernels are in the
    units of the RVs (in ppm for light curves), as in juliet.
non_linear_functions : dict
    ``{instrument: {'function': f, 'regressor': x, 'multiplicative': bool}}``, for
    light curves and radial velocities. ``f(x, parameters)`` must use
    ``jax.numpy``; ``parameters`` is the dict of all parameter values.
    ``regressor``: one row per point of the instrument (default: its times).
    Additive by default, as in juliet; applied to the deterministic model after
    the linear model (and the ramp). juliet 2.2.10 reads them for RV instruments
    but does not apply them; osiris applies them as for light curves.
ld_laws : str or dict
    Limb-darkening law of every instrument (``'quadratic'``), juliet's string
    ``'TESS-quadratic,NRS1-power-2'``, or ``{instrument: law}``.
lc_instrument_supersamp, lc_n_supersamp, lc_exptime_supersamp : list
    Supersampling (juliet): instruments, number of sub-exposures, exposure
    times (days).
priorfile, lcfilename, rvfilename, GPlceparamfile, LMlceparamfile, GPrveparamfile, LMrveparamfile : str
    juliet's text files instead of the arguments above.
input_folder : str
    A folder with the input files of an osiris or juliet fit (``lc.txt`` or
    ``lc.dat``, ``priors.txt``/``priors.dat``, regressor files ...).
    Arguments given explicitly take precedence over its files.
out_folder : str
    Folder of the fit; the input files are written there (unless it holds
    another fit: then :meth:`fit` decides).
verbose : bool
groups : dict
    ``{group: [instrument, ...]}``: in a prior name a group is one parameter
    shared by its instruments (``q1_TESS`` = ``q1_TESS51_TESS91``); in the
    per-instrument options, its value goes to each instrument.
planet_map : EclipseMap, EigenMap or dict
    Eclipse mapping (:mod:`osiris.maps`): a map for planet ``p1``, or
    ``{'p1': map}``.
standardise_lm : bool
    Standardise each linear regressor (mean 0, standard deviation 1), of light
    curves and radial velocities; the means and standard deviations are kept in
    ``lm_stats``.
extra_loglikelihood : function or dict
    A term added to the log-likelihood: ``f(parameters)`` returning a scalar,
    written with ``jax.numpy`` (``parameters``: the dict of all parameter values),
    or juliet's ``{'loglikelihood': f}``. :meth:`osiris.fit.load` needs it again.
filters : dict
    ``{instrument: (wavelength, transmission)}``, wavelengths in metres (as kelp
    and juliet): the filter of every light curve with a thermal phase curve (kelp's
    ``cml11`` or Hu et al.'s ``abond`` priors); its band-integrated Planck function
    gives the planet's and the star's flux. Groups work.
```

#### `load.fit(sampler='blackjax-nuts', overwrite=False, **options)`

```text
Sample the posterior, or load the finished fit from ``out_folder``.

Parameters
----------
sampler : str
    ``'blackjax-nuts'`` (default) or ``'numpyro-nuts'`` (NUTS),
    ``'blackjax-nss'`` (nested slice sampling, with the evidence ``lnZ``) or
    ``'blackjax-smc'`` (adaptive tempered SMC, with ``lnZ``); underscores
    work too.
overwrite : bool
    ``False``: an identical earlier fit in ``out_folder`` (same data,
    regressors, priors and model settings) is loaded instead of run again;
    an unfinished one of the same sampler options continues from its
    checkpoint; a different fit raises an error. ``True``: delete the
    files of any earlier fit and fit again.
**options
    Model options (juliet's): ``light_travel_delay``, ``stellar_radius``
    (R*/Rsun), ``ecclim`` (1), ``pl`` (0), ``pu`` (1) and ``ta`` (reference
    time of RV trends; default the middle of the RV times).
    NUTS (``blackjax-nuts``, ``numpyro-nuts``): ``nchains`` (4),
    ``nwarmup`` (1000), ``nsamples`` (1000 per chain), ``seed`` (0),
    ``target_accept`` (0.9), ``max_tree_depth`` (10), ``dense_mass``
    (True), ``chain_method`` (``'vectorized'``, ``'sequential'``),
    ``init`` (``'map'``, ``'prior'`` or ``{name: value}``), ``nstart`` (8),
    ``progress`` (True), ``checkpoint_every`` (600 s; None: off).
    ``blackjax-nss``: ``nlive`` (500; juliet's ``n_live_points`` works),
    ``num_delete``, ``num_inner_steps``, ``dlogz`` (0.01), ``max_steps``,
    ``nsamples``, ``seed``, ``progress``, ``checkpoint_every``.
    ``blackjax-smc``: ``nparticles`` (4000), ``ngroups`` (4 independent
    runs: their spread gives ``lnZerr``), ``target_ess`` (0.9),
    ``inner_kernel`` (``'nuts'``, ``'hmc'``), ``num_mcmc_steps`` (10),
    ``max_tree_depth`` (6, NUTS), ``num_integration_steps`` (10, HMC),
    ``target_accept`` (0.65), ``max_steps`` (1000), ``nsamples``, ``seed``,
    ``progress``, ``checkpoint_every``.
    juliet's sampler options (``nthreads``, ``dynesty_*``, ...) raise a
    ``TypeError``.

Returns
-------
osiris.fit
```

#### `load.model(strict=True, **options)`

```text
The :class:`~osiris.models.JaxModel` of this dataset (``options``: the model
options of :meth:`fit`: ``light_travel_delay``, ``stellar_radius``, ``ecclim``,
``pl``, ``pu``, ``ta``).
```

#### `load.fingerprint(model_options=None)`

```text
Hash of the data, regressors, priors and model settings (and ``model_options``).
```

### `osiris.priors.MissingPriorError(missing, problems=())`

```text
Priors that the model needs and that were not given (osiris adds none).

Attributes
----------
missing : dict
    ``{name: (reason, suggested prior or None)}``, in the order found.
problems : list of str
    Other errors in the priors found at the same time (e.g. a ramp amplitude
    without its timescale).
suggested : dict
    ``{name: (distribution, hyperparameters)}``: the suggestions, to check and
    merge into your priors (``priors.update(error.suggested)``).
```

## Results

### `osiris.fit(dataset, sampler='blackjax-nuts', overwrite=False, **options)`

```text
A finished fit: posterior draws, models and result methods.

Made by :meth:`osiris.load.fit` or :meth:`fit.load`.

Attributes
----------
posteriors : dict
    juliet's dict: ``{'posterior_samples': {name: array, 'loglike': array}}``
    and, for nested sampling and SMC, ``lnZ``, ``lnZerr``.
lc, rv : LCModel, RVModel or None
    ``lc.evaluate(instrument, ...)``, ``rv.evaluate(instrument, ...)``
    (juliet's arguments; :mod:`osiris.evaluate`).
results : osiris.results.JaxResults
    The chains, sampler statistics and settings.
model : osiris.models.JaxModel
dataset : osiris.load
sampler, out_folder, record
```

#### `fit.eigen_reference(planet='p1', nstart=8, seed=0, **model_opts)`

```text
Reference orbit of the eigenmaps of ``planet``: the map's ``reference`` (other
parameters at their prior centres), or the posterior maximum of this fit with the
uniform-eclipse control map (every harmonic free). Returns ``{name: value}`` of
every parameter (``model_opts``: ``light_travel_delay``, ``stellar_radius``, ...).
```

#### `fit.select_eigenmap(lmax=(1, 2, 3, 4), ncomp=None, planet='p1', nstart=4, seed=0, **model_opts)`

```text
Choose the degree and number of eigenmaps by BIC (as ThERESA), with the orbit and
systematics fitted alongside (posterior maximum of each model, no sampling).

The fit's map must be an :class:`~osiris.maps.EigenMap`; its ``eig1`` prior is used
for every weight and its reference orbit for every basis. ``ncomp``: list of
``N`` to try (default all, ``1 ... (lmax + 1)^2 - 1``). ``model_opts``: the model
options of the fit (default: those of this fit). Returns an astropy Table
(``lmax``, ``ncomp``, ``k``, ``lnl``, ``bic``, ``dbic``, ``seconds``) sorted by BIC;
the best is ``EigenMap(t['lmax'][0], t['ncomp'][0])``.
```

#### `fit.load(out_folder, non_linear_functions=None, extra_loglikelihood=None, verbose=False)`

```text
Reload a finished fit from its folder (no dataset object needed).

A fit with non-linear functions needs them again
(``non_linear_functions={instrument: function}``, or juliet's dicts), and
a fit with an ``extra_loglikelihood`` needs it again; only their source is
stored, to warn when a function differs.
```

#### `fit.priors` (property)

```text
(no docstring)
```

#### `fit.posteriors` (property)

```text
juliet's posterior dict (``posterior_samples``, and ``lnZ``, ``lnZerr`` for
nested sampling). With TTVs, ``posterior_samples`` also has juliet's derived
samples: the transit times ``T_p<i>_<inst>_<n>`` of ``dt_`` priors, ``P_`` and
``t0_`` of ``T_`` priors.
```

#### `fit.evaluator` (property)

```text
Posterior models of the fit (:class:`osiris.evaluate.JaxEvaluator`).
```

#### `fit.jax_model` (property)

```text
(no docstring)
```

#### `fit.planet_maps` (property)

```text
(no docstring)
```

#### `fit.values(name)`

```text
Posterior samples of ``name`` (group names allowed), its fixed value, or None.
```

#### `fit.diagnostics()`

```text
Sampler convergence per parameter (R-hat, ESS; :meth:`JaxResults.diagnostics`).
```

#### `fit.report()`

```text
One paragraph on the run, with warnings where convergence is doubtful.
```

#### `fit.summary(save=True)`

```text
Table of parameters: fitted (median and 68% interval), fixed and derived.

Derived: transit times of ``dt_`` TTV priors, period and time of transit of
``T_`` TTV priors, transit depth ``(Rp/R*)^2`` and eclipse depth (ppm), ``a/R*``
from ``rho``, the inclination, eccentricity and omega from other
parametrisations, and for a Cowan & Agol phase curve the nightside
flux, maximum, minimum and peak-to-peak amplitude (ppm) and the phase
offsets of the maximum and minimum (degrees, positive = eastward;
:meth:`phase_curve`); for the physical phase curves the same per planet
and instrument, with the dayside flux and the quantities of each model
(albedos, phase integrals, ...; :meth:`phase_curve_samples`). Saved to
``<out_folder>/summary.ecsv``.
```

#### `fit.phase_curve(suffix='_p1')`

```text
Posterior samples of the Cowan & Agol phase-curve quantities
(:func:`osiris.utils.phase_curve_quantities`) for the priors ``C1<suffix>`` ...
(``'_p1'`` or ``'_p1_MIRI'``), or None if the fit has no such phase curve.
```

#### `fit.phase_curve_samples(planet='p1', instrument=None, nsamples=4000, ngrid=720)`

```text
Posterior of the phase curve of ``planet`` in the light curve ``instrument`` (its
only one with a phase curve if None), for any model (sinusoidal, Cowan & Agol,
Lambertian, kelp, Hu et al., and their sums): a dict of arrays with
``phase`` (orbital phase from the eclipse, :func:`osiris.utils.phase_grid`), ``flux``
(``(ngrid, n)`` planet flux relative to the star, without the eclipse), the
quantities of :func:`osiris.utils.curve_quantities` (``fday``, ``fnight``, ``fmax``,
``fmin``, ``amp``, ``offset``, ``offset_min``) and the derived quantities of the
physical models (:meth:`osiris.models.JaxModel.phase_curve_parameters`), for
``nsamples`` draws (all if None).
```

#### `fit.planet_map(planet='p1', instrument=None, nsamples=2000, step=2.0)`

```text
Posterior of a fitted planet map (:class:`osiris.maps.MapPosterior`).
```

#### `fit.plots(N=1000)`

```text
Plots of this fit (:class:`osiris.plots.Plots`), with ``N`` posterior draws for
the models.
```

#### `fit.residuals(instrument, nsamples=1000, components=False)`

```text
Data, median model and residuals of one light-curve instrument, sorted in time.

Returns a dict with ``t``, ``y``, ``err``, ``model`` (full model with the GP
prediction), ``resid`` and ``index`` (positions in the input arrays). With
``components=True`` also ``planet`` (the planet model alone, 1 out of
transit and eclipse) and ``detrended`` (``y - model + planet``).
```

#### `fit.noise(bins=(8, 16, 32, 64, 128), save=True)`

```text
Noise of the residuals per light-curve instrument.

Columns: number of points, point-to-point scatter of the residuals
(ppm), median error (ppm), fitted jitter ``sigma_w`` (ppm), the ratios
``p2p / err`` and ``p2p / sqrt(err^2 + sigma_w^2)``, and the red-noise
factor beta for each bin size (1 = white noise). Saved to
``<out_folder>/noise.ecsv``.
```

#### `fit.rv_residuals(instrument, nsamples=1000)`

```text
Radial velocities, median model and residuals of one RV instrument, sorted in
time: ``t``, ``rv``, ``err``, ``model`` (offset, trend, Keplerians, linear model and
the GP prediction), ``resid``, ``index`` (positions in the input arrays); with a GP
also ``gp`` (its median prediction).
```

#### `fit.rv_noise(save=True)`

```text
Residuals of the radial velocities per instrument (in their unit): number of
points, offset ``mu``, rms of the residuals, median error, jitter ``sigma_w`` and
the reduced chi2 of the median model with the errors alone and with the jitter.
Saved to ``<out_folder>/rv_noise.ecsv``.
```

#### `fit.model_comparison(evidence=True, save=True, **is_kwargs)`

```text
BIC, AIC and (``evidence=True``) ``lnZ`` by importance sampling.

``bic = k ln n - 2 ln L_max`` with ``ln L_max`` from the best posterior draw
refined with L-BFGS; ``lnZ`` from :func:`osiris.evidence.importance_lnz`
(``is_kwargs``: ``nsamples``, ``df``, ``scale``, ``defensive``, ``seed``) with
its diagnostics (``is_pareto_k`` above 0.7: unreliable). Compare it with the
``lnZ`` of a ``blackjax-nss`` or ``blackjax-smc`` fit where you can (also in the
output of such a fit, as ``lnZ_nss`` or ``lnZ_smc``). Saved to
``<out_folder>/model_comparison.json``.

With ``positive='reject'`` maps, ``ln L_max`` is the best positive map and
``lnZ_is`` the evidence with the prior restricted to positive maps
(``is_lnZ_restricted - ln is_prior_positive``); ``positive_kept`` is the fraction
of the posterior draws kept.
```

### `osiris.evaluate.LCModel`

```text
Light-curve models of a fit (``results.lc``).
```

#### `LCModel.evaluate(instrument=None, parameter_values=None, all_samples=False, nsamples=1000, return_samples=False, t=None, GPregressors=None, LMregressors=None, return_err=False, alpha=0.68, return_components=False, evaluate_transit=False, NLregressors=None)`

```text
Model of one instrument from the posterior draws (juliet's ``evaluate``).

Parameters
----------
instrument : str
parameter_values : dict, optional
    ``{name: array of draws}`` (or ``{name: value}`` for one model) instead
    of the posterior draws; fixed parameters may be given single values.
all_samples : bool
    Use every draw (default: ``nsamples`` of them, the same ones on every
    call).
nsamples : int
return_samples : bool
    Also return the ``(ndraws, npoints)`` models of the draws (first).
t : array, optional
    Times to evaluate the model at (default: the fitted points, in the order
    of ``dataset.times_lc``). With a linear model, ``LMregressors`` (``(n, k)``),
    with a GP ``GPregressors`` (its inputs at ``t``; the GP is conditioned on
    the residuals of the data) and with a non-linear function whose regressor
    is not the time, ``NLregressors`` are needed.
return_err : bool
    Return the median and the bounds of the ``alpha`` credible interval
    (juliet's order statistics) instead of the median alone.
alpha : float
return_components : bool
    Also return (last) a dict of median components: ``p1``, ``p2``, ... (the
    model of each planet, before dilution), ``transit`` (``1 + sum(p_i - 1)``),
    ``lm`` (linear model), and osiris's ``ramp``, ``function`` and ``gp``
    where the instrument has them.
evaluate_transit : bool
    The planet model alone, with dilution and flux offset (no linear model,
    GP, ramp or non-linear function).

Returns
-------
As juliet: ``[samples], median | (median, upper, lower), [components]``.
```

### `osiris.evaluate.RVModel`

```text
Radial-velocity models of a fit (``results.rv``).
```

#### `RVModel.evaluate(instrument=None, parameter_values=None, all_samples=False, nsamples=1000, return_samples=False, t=None, GPregressors=None, LMregressors=None, return_err=False, alpha=0.68, return_components=False, evaluate_transit=False, NLregressors=None)`

```text
RV model of one instrument from the posterior draws (juliet's ``evaluate``;
arguments as :meth:`LCModel.evaluate`): offset, trend, Keplerians, linear model,
non-linear function and GP (conditioned on the residuals of the data). At new
times ``t``, an instrument with a linear model needs ``LMregressors``, one with a
GP ``GPregressors`` and one with a non-linear function of another regressor than
the time ``NLregressors``. Components: ``p1``, ``p2``, ... (Keplerian of each
planet), ``keplerian`` (their sum), ``trend``, ``mu``, and ``lm``, ``function``
and ``gp`` where the instrument has them.
```

## Many fits

### `osiris.fit_many(datasets, sampler='blackjax-nuts', overwrite=False, batch=None, nproc=1, **options)`

```text
Fit several datasets; fits of the same structure are sampled together.

Each dataset is fitted as ``dataset.fit(sampler, overwrite, **options)``
would fit it: the same folder rules (an identical finished fit is loaded, a
different one refused unless ``overwrite``), files and results. What
differs is how the posteriors are sampled.

Parameters
----------
datasets : list or dict of osiris.load
    The datasets (each with its own ``out_folder``, or None).
sampler : str
    ``'blackjax-nuts'``: fits of one structure (:func:`osiris.batch.structure`)
    share one compiled program (no checkpoints: every fit is saved as soon as
    its call is done, so an interrupted run loses at most the fits of that
    call). Other samplers run the fits one after the other.
overwrite : bool
    As :meth:`osiris.load.fit`.
batch : int or None
    Fits vmapped at once (:func:`osiris.batch.default_batch`: up to 32 on a
    GPU, 1 on a CPU, where fits then run one after the other in one compiled
    program).
nproc : int
    Worker processes, each with a share of the fits (needs an ``out_folder``
    for every dataset, and functions of your own that can be pickled:
    defined at module level). One JAX process keeps about 2.7 CPU cores busy
    and needs about 1-1.5 GB: a few workers at most on a CPU; 1 on a GPU.
**options
    Sampler and model options of :meth:`osiris.load.fit`, the same for every
    fit. With blackjax-nuts a fit's random keys come from ``seed`` and its
    position in ``datasets``, so its draws do not depend on which fits run
    with it; other samplers run each fit as ``dataset.fit`` would.

Returns
-------
list or dict
    One :class:`osiris.fit` per dataset (as ``datasets``), or the exception
    that stopped that fit (a warning says which).
```

### `osiris.batch.structure(model)`

```text
Key of everything a compiled log density of ``model`` bakes in: instruments, their
model configuration, parameter names and prior types (with softplus scales), fixed
parameter names, model options, TTVs, functions of your own and the array keys and
trailing shapes of the data. Fits with equal keys can be batched.
```

### `osiris.batch.run_batch(models, sampler='blackjax-nuts', batch=None, seeds=None, callback=None, **options)`

```text
Sample the posteriors of several :class:`~osiris.models.JaxModel` together.

Parameters
----------
models : list of JaxModel
    Fits to sample; those of the same :func:`structure` share one compiled
    program (blackjax NUTS, every fit with its own adaptation).
sampler : str
    ``'blackjax-nuts'`` (the only batched sampler).
batch : int or None
    Fits vmapped at once within a structure (``jax.lax.map`` batch size);
    default :func:`default_batch` (up to 32 on a GPU, 1 on a CPU).
seeds : list of int or None
    Per fit, a number that makes its random keys (with ``seed``), e.g. its
    index: the draws of a fit then do not depend on the other fits run with
    it (exactly so on a CPU for fits of equal length; fits padded to a
    longer one sum their points in another order). None: the position of
    the fit in its group.
callback : callable or None
    ``callback(i, result)`` for fit ``i`` (index into ``models``) as soon as
    it is done (a JaxResults, or the exception that stopped it).
**options
    The options of :func:`~osiris.samplers.run_sampler` for blackjax-nuts
    (``chain_method`` and ``checkpoint_every`` are ignored: chains are
    vmapped, and finished fits are handed to ``callback`` instead).

Returns
-------
list
    One :class:`~osiris.results.JaxResults` per model, or the exception
    that stopped that fit (e.g. no finite starting point).
```

### `osiris.batch.default_batch(nfits)`

```text
Fits vmapped at once by default: up to :data:`GPU_BATCH` (32) on a GPU/TPU, 1 on a CPU.

NUTS trees differ in size from draw to draw, and vmapped chains move in
lockstep, each iteration costing the largest tree of all lanes. On a CPU
the lanes are computed one after the other, so vmapping fits only adds
that cost (8 fits x 4 chains: 1.9 times slower in jstark); there the fits
run one after the other inside one compiled program instead (one
compilation). On a GPU the lanes run in parallel, but the more lanes, the
larger the largest tree: on a V100, 256 fits of 1000 points took 12.6 s
per fit with 32 at once and 14.0 s with all 256 (jstark notes 5.17).
```

## Plots

### `osiris.plots.Plots(fit, N=1000)`

```text
Plots of a fit (:meth:`osiris.fit.plots`).

Parameters
----------
fit : osiris.fit
    A finished fit (or one reloaded with :meth:`osiris.fit.load`).
N : int
    Number of posterior draws for the models (the same draws in every plot).

Main methods
------------
full_model_lc(instruments=None, save=False, nrandom=50, quantile_models=True)
    Light curves with the full model and residuals, one figure per instrument.
phase_folded_lc(phmin=0.8, instruments=None, planet='p1', highres=False, ...)
    Detrended, phase-folded light curves with the planet model (transit, eclipse and
    phase-curve panels).
full_model_rv(instruments=None, save=False, nrandom=50, quantile_models=True, highres=None)
    Radial velocities (offsets removed) with the full model and residuals.
phase_folded_rv(planets=None, instruments=None, nrandom=50, quantile_models=True, nbin=10)
    Radial velocities folded on each planet's orbit, everything else removed.
plot_rv(nrandom=300, save=False)
    One overview figure: RV time series and the folded orbit of every planet.
plot_gp(instruments=None, highres=False, one_plot=False, ...)
    GP component against its regressor (light-curve or RV instruments).
compute_gp_model(instrument=None, highres=None, ...)
    GP mean and 68% band at the posterior medians.
plot_fake_allan_deviation(instruments=None, binmax=10, method='pipe', timeunit=None)
    Noise of the light-curve residuals against bin size.
plot_corner(planet_only=False, param_list=None, save=True)
    Corner plot of the posteriors (needs ``corner``).
plot_map, plot_map_summary, plot_disk, plot_hotspot, plot_lon_profile, plot_eclipse_signal
    Planet maps (:mod:`osiris.mapplots`), from one map posterior of ``N`` draws.

Figures are saved (``save=True``) into the fit's ``out_folder``.
```

#### `Plots.full_model_lc(instruments=None, save=False, nrandom=50, quantile_models=True)`

```text
Light curves with the full fitted model (median, and the 68% band or ``nrandom``
random draws) and residuals, one figure per instrument.

Parameters
----------
instruments : list, str or None
    Instruments (or groups) to plot; None: all light curves.
save : bool
    Save each figure as ``<out_folder>/full_model_<instrument>.png``.
nrandom : int
    Number of random posterior models drawn when ``quantile_models`` is False.
quantile_models : bool
    Plot the 68% credible band (True) or ``nrandom`` random models (False).

Returns
-------
all_fig, all_axs1, all_axs2 : lists of figures, data axes and residual axes.
```

#### `Plots.detrend_data(phmin, instruments, planet='p1')`

```text
Detrended light curves (``self.detrended_data``, errors with ``sigma_w`` in
``self.detrended_errs``) and their phases (``self.phase``).

The full model is ``((T F1 + F2) + LM) * ramp`` times (or plus) the non-linear
function, plus the GP, with ``F1 = D / (1 + D mflux)`` and ``F2 = (1 - D) / (1 + D
mflux)``; everything but the planet model ``T`` is taken out (posterior medians).
```

#### `Plots.detrend_model(instruments, phmin, highres, planet='p1')`

```text
Planet-only models (no dilution, offsets, systematics or GP; uncertainties of the
planet parameters only) at the data, or with ``highres`` at 10000 times over the
phases of the data (``self.planet_only_models``: samples, median, upper, lower).
```

#### `Plots.phase_folded_lc(phmin=0.8, instruments=None, planet='p1', highres=False, nrandom=50, quantile_models=True, one_plot=None, figsize=(9, 5.4), pycheops_binning=False, nos_bin_tra=20, nos_bin_pc=30, window=1.0)`

```text
Phase-folded, detrended light curves with the planet model and residuals.

The kind of fit (transit, eclipse, phase curve) decides the panels: one
transit/eclipse panel, or with a phase curve also a full-orbit panel (ppm).

Parameters
----------
phmin : float
    Phases are in ``[phmin - 1, phmin)``.
instruments : list, str or None
    Instruments (or groups); None: all light curves.
planet : str
    Planet to fold on (``'p1'``, ``'p2'``, ...).
highres : bool
    Planet models at 10000 phases instead of at the data.
nrandom : int
    Random posterior models when ``quantile_models`` is False.
quantile_models : bool
    68% band (True) or ``nrandom`` random models.
one_plot : bool or None
    One figure for all instruments (None: if all instruments are plotted).
figsize : tuple
pycheops_binning : bool
    Bins of equal phase width (pycheops ``lcbin``) instead of bins of consecutive
    points (juliet's).
nos_bin_tra, nos_bin_pc : int
    Number of points per bin (juliet binning) or number of bins (pycheops
    binning) of the transit/eclipse and phase-curve panels.
window : float
    Half-width of the transit/eclipse panels in units of the transit duration T14
    (the binning uses ``window + 0.1``).

Returns
-------
One figure: ``fig, ax1, ax2, ax3, ax4``; otherwise lists ``figs_all, axs1_all,
axs2_all, axs3_all, axs4_all`` (``ax3``, ``ax4``: phase-curve panels, or None).
```

#### `Plots.plot_fake_allan_deviation(instruments=None, binmax=10, method='pipe', timeunit=None)`

```text
Noise of the residuals (data minus the median full model) against bin size, one
figure per light curve (:func:`osiris.utils.fake_allan_deviation`).

Parameters
----------
instruments : list, str or None
    Light-curve instruments (or groups); None: all. (Not for RVs: their sparse
    sampling makes the curve uninformative.)
binmax : int
    Bin sizes go up to ``n / binmax`` points.
method : {'pipe', 'std', 'rms', 'astropy'}
    Scatter of the binned residuals.
timeunit : {'d', 'hr', 'min'} or None
    Unit of the secondary (time) axis; None: chosen from the time span.

Returns
-------
figs_all, axs_all, binsize_all, noise_all, white_noise_all : lists, per instrument.
```

#### `Plots.plot_corner(planet_only=False, param_list=None, save=True)`

```text
Corner plot of the posteriors (needs ``corner``).

Parameters
----------
planet_only : bool
    Planet parameters only (with ``q1``/``q2`` and ``rho``).
param_list : list of str or None
    Only these parameters.
save : bool
    Save as ``<out_folder>/corner_plot.png``.

Returns
-------
fig : the corner figure.
```

#### `Plots.plot_gp(instruments=None, highres=False, one_plot=False, figsize=(9, 5.4), pycheops_binning=False, xlabel='GP regressor', robust_errors=False, plot_errorbars=False, parameter_vector=None, nos_bin=20, with_offset=True, gp_variance=True)`

```text
GP component against its regressor: the data the GP is fitted to (data minus the
deterministic model), binned, and the GP with its 68% band.

A GP with a long timescale and the offset (``mflux`` of a light curve, ``mu`` of
RVs) both move the level of the model, so the GP's own level is uncertain even when
their sum is not. By default (``with_offset``) the GP of every draw is shifted by
that draw's offset level minus its median (for light curves the level
``1 / (1 + D mflux)``): the band then shows how well the data fix the GP's shape and
the level together, not the trade-off between the two. The GP's own predictive
variance (``gp_variance``) is added to that spread, so the band is the uncertainty
of the GP signal (spread of the draws' GP means plus the variance of the GP given
the data, law of total variance).

Parameters
----------
instruments : list, str or None
    Instruments with a GP, light curves or radial velocities (not both in one
    call); None: every light curve with a GP (else every RV instrument with one).
highres : bool
    The GP at 10000 values of the regressor (:meth:`compute_gp_model`).
one_plot : bool
    One figure for all instruments (assumes the same GP for all of them).
figsize : tuple
pycheops_binning : bool
    Bins of equal width instead of bins of consecutive points.
xlabel : str
robust_errors : bool
    The band from :meth:`compute_gp_model` (GP at the posterior medians) instead
    of the spread of the GP predictions of the draws.
plot_errorbars : bool
    Error bars on the points (always for RVs).
parameter_vector : dict or None
    ``{prior name: value}`` replacing posterior medians in :meth:`compute_gp_model`.
nos_bin : int
    Points per bin (or number of bins with ``pycheops_binning``). RVs are not
    binned.
with_offset : bool
    Shift each draw's GP by its offset's departure from the median (see above).
    False: the GP of the draws alone, its band widened by the GP-offset trade-off.
    (``robust_errors`` and ``highres`` use the GP at the posterior medians, with
    no such trade-off.)
gp_variance : bool
    Add the GP's predictive variance at the posterior medians
    (:meth:`compute_gp_model`) to the spread of the draws. False: the spread of
    the draws' GP means alone (narrower: the uncertainty of the mean function).

Returns
-------
``fig, axs`` with ``one_plot``, else lists ``fig_all, axs_all``.
```

#### `Plots.compute_gp_model(instrument=None, highres=None, times=None, pred_time=None, resids=None, errors=None, parameter_vector=None)`

```text
GP mean and 68% band (``(3, n)``: mean, mean + std, mean - std) at the posterior
medians, conditioned on the data the GP is fitted to (with errors that include
``sigma_w``; the GP has no jitter of its own), for a light-curve or RV instrument.

Parameters
----------
instrument : str or None
    Instrument whose GP (kernel and medians) is used; None with ``times``: the
    first instrument with a GP.
highres : bool or None
    Without ``times``: predict at 10000 values over the regressor's range (True)
    or at the data (False).
times, resids, errors : arrays, optional
    Regressor values, data and errors to condition on (default: the instrument's).
pred_time : array, optional
    Regressor values to predict at.
parameter_vector : dict or None
    ``{prior name: value}`` replacing posterior medians.
```

#### `Plots.plot_rv(nrandom=300, save=False)`

```text
Radial velocities: time series, and phase-folded orbit of every planet.

Offsets, linear models, non-linear functions and GPs are subtracted from the data, so the time series
shows the Keplerians and the trend; the folded panels also have the trend and
the other planets subtracted (all at the posterior medians). Errors include the
jitter. Lines are the median model, bands its 68% interval. Phase 0 is the
transit (conjunction).

Parameters
----------
nrandom : int
    Posterior samples for the models.
save : bool
    Save the figure as ``<out_folder>/rv.png``.

Returns
-------
fig, axes : the figure and its axes (first row data and models, second row
    residuals; first column the time series).
```

#### `Plots.full_model_rv(instruments=None, save=False, nrandom=50, quantile_models=True, highres=None)`

```text
Radial velocities (offset removed) with the full model (Keplerians, trend, linear
model and GP; median, and the 68% band or ``nrandom`` random draws) and residuals,
one figure per RV instrument. Errors include the jitter.

Parameters
----------
instruments : list, str or None
    RV instruments (or groups); None: all.
save : bool
    Save each figure as ``<out_folder>/full_model_rv_<instrument>.png``.
nrandom : int
    Random posterior models when ``quantile_models`` is False.
quantile_models : bool
    68% band (True) or ``nrandom`` random models.
highres : bool or None
    The model on a fine time grid (True) or at the data (False). The grid needs
    an instrument without a linear model whose GP and non-linear function (if
    any) have the time as their regressor; None: the grid where possible.

Returns
-------
all_fig, all_axs1, all_axs2 : lists of figures, data axes and residual axes.
```

#### `Plots.phase_folded_rv(planets=None, instruments=None, nrandom=50, quantile_models=True, nbin=10, save=False)`

```text
Radial velocities folded on the orbit of each planet, with the offsets, trend,
linear models, GPs and the other planets subtracted (posterior medians), the
planet's Keplerian (median, and the 68% band or ``nrandom`` random draws), binned
points and residuals; one figure per planet. Phase 0 is the transit (conjunction);
errors include the jitter.

Parameters
----------
planets : list, str or None
    Planets (``'p1'``, ...); None: every planet with an RV semi-amplitude.
instruments : list, str or None
    RV instruments (or groups); None: all.
nrandom : int
    Posterior draws for the Keplerian band, or random Keplerians plotted when
    ``quantile_models`` is False.
quantile_models : bool
nbin : int
    Number of equal phase bins of the weighted means (0: none).
save : bool
    Save each figure as ``<out_folder>/phase_folded_rv_<planet>.png``.

Returns
-------
figs, axs1, axs2 : lists (one per planet) of figures, data axes and residual axes.
```

#### `Plots.map_posterior(planet='p1')`

```text
The map posterior of ``planet`` (:meth:`osiris.fit.planet_map`, ``N`` draws on a
2-degree grid), computed once for all map plots.
```

#### `Plots.plot_map(planet='p1', what='median', save=False, **kw)`

```text
One map of the posterior (:func:`osiris.mapplots.plot_map`): ``what`` =
``'median'``, ``'sd'``, ``'snr'``, ``'temperature'`` or ``'temperature_sd'`` (with
``wave``, ``response``, ``teff_star`` or ``stellar_flux``); ``kw``: its other
options (``projection``, ``hotspot``, ``contours``, ``cmap``, ...). Saved as
``map_<what>_<planet>.png``. Returns the axes.
```

#### `Plots.plot_map_summary(planet='p1', save=False, **tb)`

```text
Median map, its standard deviation and median/sd, and the brightness
temperature when ``tb`` (``wave``, ``teff_star`` or ``stellar_flux``, ...) is given
(:func:`osiris.mapplots.plot_map_summary`). Saved as ``map_summary_<planet>.png``.
```

#### `Plots.plot_disk(planet='p1', phases=(0.25, 0.4, 0.5, 0.6, 0.75), save=False, cmap='inferno')`

```text
The median map as the observer sees it at several orbital phases
(:func:`osiris.mapplots.plot_disk`). Saved as ``map_disk_<planet>.png``.
```

#### `Plots.plot_hotspot(planet='p1', save=False, ax=None, color='C0', label=None)`

```text
Posterior of the hot-spot position (:func:`osiris.mapplots.plot_hotspot`). Saved
as ``map_hotspot_<planet>.png``. Returns the axes.
```

#### `Plots.plot_lon_profile(planet='p1', save=False, ax=None, color='C0', label=None)`

```text
Latitude-averaged map against longitude (:func:`osiris.mapplots.plot_lon_profile`).
Saved as ``map_lon_profile_<planet>.png``. Returns the axes.
```

#### `Plots.plot_eclipse_signal(instrument, planet='p1', save=False, **kw)`

```text
The eclipse-mapping signal around every eclipse of a light curve
(:func:`osiris.mapplots.plot_eclipse_signal`; ``kw``: ``binsize``, ``window``,
``nsamples``, ...). Saved as ``map_eclipse_signal_<instrument>.png``. Returns the
axes.
```

## Phase curves

### `osiris.models.phasecurves.phase_angle(t, t0, per)`

```text
Phase angle of a circular, edge-on orbit, as kelp and juliet compute it:
``2 pi phase - pi`` with ``phase = ((t - t0) mod P) / P`` (``t0``: the time of
transit). 0 at the eclipse, negative before it.
```

### `osiris.models.phasecurves.lambertian(sin_wf, cos_wf, cosi, dist, a, p, ag)`

```text
Lambertian reflection of juliet (``aglambert``; Deline et al. 2022):
``A_g (Rp / r)^2 [sin a + (pi - a) cos a] / pi`` with ``cos a = -sin(w + f) sin i``
and ``r = a / dist`` (``dist = (1 + e cos f) / (1 - e^2)``); ``sin_wf``, ``cos_wf``:
sine and cosine of ``omega + f``; ``a`` in stellar radii, ``p = Rp/R*``.
```

### `osiris.models.phasecurves.homogeneous_reflection(alpha, omega, g)`

```text
Reflection by a homogeneous sphere (kelp ``reflected_phase_curve``): returns
``(Psi, A_g)``, the normalised phase function (1 at full phase) and the geometric
albedo of the single-scattering albedo ``omega`` and asymmetry factor ``g``. The
flux is ``A_g Psi (Rp/a)^2``.
```

### `osiris.models.phasecurves.inhomogeneous_reflection(alpha, w0, wp, x1, x2, ag)`

```text
Reflection by a two-region sphere (kelp ``reflected_phase_curve_inhomogeneous``):
returns ``(Psi, g, valid)``: the phase function normalised to its maximum over the
orbit (so the flux is ``A_g Psi (Rp/a)^2`` and ``A_g`` is the peak reflectivity), the
asymmetry factor that gives the geometric albedo ``ag``, and whether the parameters
are allowed (``g`` exists, ``x1 <= x2``, ``w0 + wp <= 1``).
```

### `osiris.models.phasecurves.kelp_thermal_grid(hotspot_offset, omega_drag, alpha, c11, teff, a, p, fprime, table)`

```text
kelp's thermal phase curve (``thermal_phase_curve`` with ``A_B = 0``, as juliet
calls it) on :data:`PHASE_GRID`: the flux of the planet relative to the star.

The temperature map is ``T = f T_s a^-1/2 (1 + h_11(theta, phi + pi/2 + offset))``
(``hotspot_offset`` in radians, ``a`` in stellar radii, ``f``: ``fprime``); its band
flux, weighted by the projected area, is integrated over the visible hemisphere. The
sub-observer longitude at phase angle ``xi`` is ``-xi``.
```

### `osiris.models.phasecurves.band_planck_table(wavelength, transmission, tmin=1.0, tmax=100000.0, n=4096)`

```text
Table of ``ln int B_lambda(T) S(lambda) d lambda`` (the trapezoidal rule over the
filter's own wavelengths, as kelp integrates it) and its derivative in ``ln T``, on
``n`` temperatures log-spaced from ``tmin`` to ``tmax`` (K). ``wavelength`` in metres,
increasing; ``transmission`` >= 0. Returns a tuple of NumPy arrays for
:func:`band_planck`.
```

### `osiris.models.phasecurves.hu_profile(eps)`

```text
Thermal phase function ``P(xi)`` of the Cowan & Agol (2011) rotating photosphere
(Hu et al. 2015 Eq. 6) on the longitudes ``-pi + 2 pi j / 1024``, for the heat
redistribution efficiency ``eps`` (any sign: ``eps < 0`` is the mirror image). Cubic
interpolation in ``log10 |eps|`` of a table from 1e-3 to 1e4; below, linear in
``|eps|`` towards local equilibrium ``max(cos xi, 0)^1/4``; above, linear in ``1/|eps|``
towards the uniform ``pi^-1/4``.
```

### `osiris.models.phasecurves.hu_reflection_phase(alpha, xi1, xi2)`

```text
Phase function of the extra reflectivity of Hu et al. (2015) Eq. (A.1)-(A.8):
``(2/pi) int cos(xi) cos(xi + alpha) d xi`` over the visible, lit local longitudes
``xi`` outside the darker band ``[xi1, xi2]`` (radians). Equal to the Lambert phase
function when the band is empty.
```

### `osiris.models.phasecurves.hu_phase_integral(xi1, xi2, nodes=12)`

```text
``q'(xi1, xi2) = int_{-pi}^{pi} Phi'(alpha) |sin alpha| d alpha`` (Hu et al. 2015
Eq. A.9; 3/2 for an empty band): Gauss-Legendre on each smooth piece.
```

### `osiris.models.phasecurves.hu_boundaries(P, T0, tcond)`

```text
Longitudes ``(xi1, xi2)`` (radians) of the dayside band where ``T0 P(xi) > tcond``
(Hu et al. 2015 Sect. 3.3: no clouds, or molten surface): the crossings of the
profile on its grid, linearly interpolated. ``xi1 = xi2`` (no band) where the whole
dayside is colder; ``(-pi/2, pi/2)`` where it is all hotter.
```

### `osiris.models.phasecurves.hu_thermal_grid(P, abond, fgreen, teff, a, p, table)`

```text
Thermal flux of Hu et al. (2015) Eqs. (4), (5), (7) on :data:`PHASE_GRID`:
``T = f T_s a^-1/2 (1 - A_B)^1/4 cos^1/4(lat) P(xi)`` with ``xi = phi - alpha`` (``P``:
the profile of :func:`hu_profile`), integrated over the visible hemisphere.
```

### `osiris.models.phasecurves.periodic_interp(Fg, alpha)`

```text
Value at ``alpha`` of a periodic function sampled on :data:`PHASE_GRID`: cubic
Hermite interpolation with the derivatives of its Fourier series (fourth order).
```

### `osiris.utils.curve_quantities(F)`

```text
Quantities of phase curves ``F`` (``(ngrid, nsamples)``, relative flux) on
:func:`phase_grid`: ``fday`` (at the eclipse), ``fnight`` (at the transit), ``fmax``,
``fmin``, ``amp`` (``fmax - fmin``), ``offset`` (degrees of phase of the maximum
*before* the eclipse: positive = hot spot or bright region east of the substellar
point) and ``offset_min`` (of the minimum before the transit), with the extrema
refined by a parabola through the grid neighbours.
```

## Eclipse maps

### `osiris.maps.EclipseMap(lmax=2, npix=None, grid=None, margin=30.0, order=20, uniform_eclipse=False, positive='pixels', transform='softplus', scale=None)`

```text
Settings of a planet map.

Parameters
----------
lmax : int
    Degree of the spherical-harmonic expansion (``(lmax + 1)^2`` coefficients).
npix : int or None
    Number of pixels (free parameters); default :func:`default_npix`. At least the
    number of coefficients.
grid : (lat, lon) or None
    Your pixel positions in degrees (default: :func:`fibonacci_grid`).
margin : float
    Minutes added around each eclipse to the windows where the occultation is
    computed (plus three times the prior width of ``t0`` and ``P``). Parameters
    that move an eclipse out of the windows are rejected.
order : int
    Order of starry's numerical integral for occultations (20: better than 1e-4 ppm).
uniform_eclipse : bool
    Control model without eclipse mapping: the map's disk-integrated phase curve
    (the same model freedom as the map) with the eclipse of a uniformly bright disk,
    ``F_rot(t) x visible fraction`` (the eclipse of a Fourier phase-curve model).
    Compared with the map (``False``), it tells whether the eclipse shape carries
    spatial information.
positive : str
    ``'pixels'`` (default, as Hammond et al. 2024): positivity only through the
    pixel priors; the harmonic map, a least-squares fit through the pixel values,
    can dip below zero between pixels (``map_negfrac`` in the summary).
    ``'grid'``: in addition, maps negative on a 3-degree grid are penalised in the
    likelihood by ``-1/2 sum (v / 1 ppm)^2`` over the negative values ``v``: a steep but
    smooth wall (a hard rejection stopped the optimiser and NUTS when most starting
    points were negative, as with log-uniform pixels). Zero for positive maps.
    ``'reject'``: sample without a constraint, then drop the posterior draws whose map
    is negative anywhere on a 2-degree grid. This is exactly the posterior with a
    hard positivity prior; ``model_comparison`` corrects ``ln Z`` for the fraction of
    prior maps that are positive, and the fit reports the fraction of draws kept
    (run longer chains if it is small). JAX samplers (NUTS, NSS: its ``lnZ`` is
    corrected the same way).
transform : str
    How the samplers move the (positive) pixels. ``'softplus'`` (default):
    ``x = lo + scale * softplus(z)``, linear above ``scale`` and logarithmic below.
    The data constrain only ``(lmax + 1)^2`` combinations of the pixels, which are
    linear in the pixels; with more pixels than that, the free directions are flat
    planes in linear coordinates but curved valleys in log coordinates, where NUTS
    needs ~1000 steps per draw. ``'log'``: the usual log transform (fine for
    ``npix = (lmax + 1)^2``). The priors are the same either way.
scale : float or None
    Softplus scale (pixel units); default a quarter of the prior median (log-normal:
    ``exp(mu)``, log-uniform: ``sqrt(lo hi)``).
```

### `osiris.maps.EigenMap(lmax=2, ncomp=None, reference=None, points='all', margin=30.0, order=20, uniform_eclipse=False, positive='reject', basis=None)`

```text
Settings of a planet map fitted with eigenmaps (Rauscher et al. 2018; ThERESA).

The free parameters are the uniform-map flux ``fmap_<planet>`` (the ``Y00``
coefficient: the planet flux of a uniformly bright planet) and the weights
``eig1_<planet> ... eig<N>_<planet>`` of the ``N`` strongest eigenmaps. The eigenmaps
are the principal components of the light curves of the ``l >= 1`` harmonics at a
reference orbit (each light curve's mean removed, since the baseline flux is
fitted): combinations of harmonics whose light curves are orthogonal over the
data, ranked by their signal. Each is scaled so that its light curve has an rms of
1, so a weight is the rms (stellar-flux units) of that component's light curve.

The eigenmaps are fixed combinations of harmonics: the model stays the exact starry
map with its occultation, and the orbit can still be fitted (ThERESA fixes it); away
from the reference orbit the basis is just less optimal.

Parameters
----------
lmax : int
    Degree of the spherical-harmonic expansion (>= 1).
ncomp : int or None
    Number of eigenmaps ``N`` (default: all, ``(lmax + 1)^2 - 1``). Choose ``lmax`` and
    ``N`` by BIC (:meth:`osiris.fit.select_eigenmap`).
reference : dict or None
    Orbit at which the eigenmaps are computed: ``{'t0_p1': ..., 'P_p1': ..., 'a_p1': ...,
    'b_p1': ..., 'p_p1': ...}`` (any parameter names of the fit; others from the
    prior centres). None: osiris finds it when the fit starts, as the posterior
    maximum of the same fit with the uniform-eclipse control map (all harmonics free).
points : str
    Data points that define the components: ``'all'`` (default, as ThERESA) or
    ``'eclipse'`` (only the occultation windows: the basis of the eclipse signal).
positive : str
    Eigenmaps have no pixels to keep the map positive. ``'reject'`` (default): sample
    without a constraint, then drop the draws whose map is negative anywhere on a
    2-degree grid: the posterior with a hard positivity prior (``ln Z`` corrected for
    the positive fraction of the prior; the fraction of draws kept is reported, run
    longer chains if it is small; JAX NUTS or NSS). ``'grid'``: the soft wall of
    :class:`EclipseMap` (steep: about half of the NUTS transitions diverge on WASP-43 b).
    ``'none'``: no constraint (``map_negfrac`` in the summary). The BIC scan of
    :meth:`osiris.fit.select_eigenmap` uses the wall for ``'reject'`` (an optimiser
    follows it well).
margin, order, uniform_eclipse
    As :class:`EclipseMap`.
basis : dict or None
    A computed basis (from :meth:`spec`); normally left to the fit.
```

### `osiris.maps.MapPosterior(emap, pixels, inc, p, step=2.0)`

```text
Posterior of a planet map (from :meth:`osiris.fit.planet_map`).

Attributes
----------
emap : EclipseMap
y : ndarray
    ``(ndraw, ncoef)`` harmonic coefficients (stellar-flux units).
pixels : ndarray
    ``(ndraw, npix)`` pixel values.
inc, p : ndarray
    Orbital inclination (degrees) and radius ratio per draw.
lat, lon : ndarray
    The grid (degrees) of :attr:`maps`.
maps : ndarray
    ``(ndraw, nlat, nlon)`` map values (stellar-flux units).
quantities : dict
    Per draw (degrees, stellar-flux units): ``hotspot_lon``, ``hotspot_lat`` (map
    maximum), ``hotspot_lonmean`` (maximum of the latitude-averaged map,
    ``cos(lat)`` weights), ``map_min``, ``map_negfrac`` (area fraction below 0) and
    the disk-integrated phase curve: ``fday`` (at the eclipse), ``fnight`` (at the
    transit), ``fmax``, ``fmin``, ``amp``, ``offset`` (phase of the maximum before
    the eclipse, degrees, positive east), ``offset_min`` (minimum before the
    transit), as :func:`osiris.utils.phase_curve_quantities`.
```

#### `MapPosterior.phase_curve(phase)`

```text
``(ndraw, nphase)`` disk-integrated planet flux (no occultation) at orbital
phases (0: transit, 0.5: eclipse).
```

#### `MapPosterior.summary()`

```text
``{name: (median, +err, -err)}`` of the quantities (ppm for fluxes).
```

#### `MapPosterior.median_map()`

```text
(no docstring)
```

#### `MapPosterior.sd_map()`

```text
(no docstring)
```

#### `MapPosterior.temperature_maps(wave, response=None, teff_star=None, stellar_flux=None, nsamples=None)`

```text
Brightness-temperature maps ``(ndraw, nlat, nlon)`` in K.

A map value ``v`` (planet-to-star flux of a uniform planet that bright) is the
intensity ratio ``v / p^2``; the planet's band-integrated Planck intensity is
that ratio times the star's (blackbody at ``teff_star``, or ``stellar_flux`` on
``wave``), inverted for the temperature. ``wave`` in micron; ``response``:
bandpass throughput (default flat, photon-weighted).
```

### `osiris.maps.scale_map_priors(priors, factor, planet='p1')`

```text
``priors`` with the map priors of ``planet`` scaled by ``factor``: ``fmap``, the
eigenmap weights (``eig``, ``eig1`` ...) and the pixels (``pix``, ``pix0`` ...), with
or without a dataset suffix. Map values and weights are in units of the stellar flux,
so a bin whose eclipse is ``factor`` times the white-light one gets the white-light
priors times ``factor`` (every hyperparameter of uniform, log-uniform, normal,
truncated-normal, log-normal, modified-Jeffreys and fixed priors). Other priors are
returned unchanged. Called explicitly, e.g. in the ``priors`` function of a
fit of spectroscopic light curves::

    def priors(info):
        return scale_map_priors(white_priors, depth_ratio(info['wave']))
```

### `osiris.maps.lognormal_prior(mean, sd)`

```text
``('lognormal', [mean, sd])``: a log-normal prior with this mean and standard deviation
of the value. Kept for older scripts; the tuple itself is the same prior.
```

## Lower level

### `osiris.models.model.JaxModel(data, priors, ld_laws='quadratic', non_linear=None, supersample=None, aliases=None, pl=0.0, pu=1.0, ecclim=1.0, light_travel_delay=False, stellar_radius=None, rvs=None, ta=None, maps=None, extra_loglikelihood=None, filters=None, strict=True)`

```text
Light-curve model and log-likelihood of every dataset of a fit.

Parameters
----------
data : dict
    ``{dataset: {'t', 'y', 'e', 'X', 'G' (optional), 'ramp_x', 'N' (optional)}}``:
    times, fluxes, errors, linear regressors ``X``, GP regressor ``G``, ramp
    time and the regressor of the non-linear function.
priors : dict
    Complete priors in juliet's dict form (:func:`osiris.priors.normalise_priors`).
ld_laws : str
    juliet's limb-darkening string (``'quadratic'`` or
    ``'V1-quadratic,V2-squareroot'``).
non_linear : dict or None
    ``{dataset: {'function': f, 'multiplicative': bool}}``; ``f(x,
    parameters)`` must be written with ``jax.numpy``. Exponential ramps
    come from the priors (``rampamp_<ds>``/``ramptau_<ds>``, or
    ``rampamp1_<ds>``, ``ramptau1_<ds>``, ...).
supersample : dict or None
    ``{dataset: (n, exposure time in days)}``.
aliases : dict or None
    Group names of parameters, given to the non-linear functions.
pl, pu, ecclim, light_travel_delay
    juliet.fit options (radius-ratio limits of the r1/r2
    parametrisation, maximum eccentricity).
maps : dict or None
    ``{planet tag: EclipseMap or EigenMap (or its spec dict)}``: planets with a map,
    used for every dataset that its priors (``pix<k>_<tag>[_...]``, or
    ``fmap_<tag>[_...]``) apply to.
extra_loglikelihood : function or dict or None
    ``f(parameters) -> scalar`` (``jax.numpy``) added to the log-likelihood, or
    juliet's ``{'loglikelihood': f}``.
filters : dict or None
    ``{dataset: (wavelength in metres, transmission)}``: the filters of datasets
    with a thermal phase curve (kelp's or Hu et al.'s).
strict : bool
    Raise :class:`~osiris.priors.MissingPriorError` for missing priors (default).
    ``False`` records them in ``missing`` and ``problems`` instead (the model
    cannot be evaluated then).
```

#### `JaxModel.log_likelihood(x, data=None)`

```text
Log-likelihood of the free parameter values ``x`` (juliet's order: ``prior_set.free``).
```

#### `JaxModel.log_density(z, data=None)`

```text
Log posterior density of the unconstrained parameters ``z`` (for samplers).
```

#### `JaxModel.params(x, fixed=None)`

```text
Parameter dict (free values ``x`` and the fixed ones; ``fixed``: ``{name: value}``
replacing the model's fixed values).
```

#### `JaxModel.components(pv, inst, data=None)`

```text
Model of one dataset for the parameter dict ``pv``.

Returns a dict with ``planet`` (``M``, the sum of the planet models
before dilution, 1 without planets), ``linear`` (the linear model,
zeros without one), ``ramp`` (the exponential ramp, ones without
one), ``function`` (your non-linear function; 1 or 0 without one, as
``multiplicative`` in the dataset's config), ``model`` (the full
deterministic model, ``(M_diluted + linear) * ramp * f`` or
``(M_diluted + linear) * ramp + f``), ``variance`` and ``valid``
(False where juliet rejects the parameters).
```

#### `JaxModel.rv_components(pv, inst, data=None)`

```text
RV model of one instrument: ``model`` (the deterministic model: offset + trend +
Keplerians + linear model, then plus or times the non-linear function),
``linear`` (zeros without one), ``function`` (with a non-linear function), ``variance``
(``err^2 + sigma_w^2``), ``valid`` (juliet: periods increasing with the planet
number, e <= ecclim). A GP is not included (:meth:`gp_prediction`).
```

#### `JaxModel.planet_model(pv, inst, t, parts=False)`

```text
Planet model of a dataset (before dilution, as ``components(...)['planet']``) at
any times ``t`` (supersampled as the dataset); ``parts=True``: ``(M, [model of
each planet])``.
```

#### `JaxModel.planet_phase_curve(pv, inst, planet, phase)`

```text
Flux of the planet ``planet`` relative to the star in dataset ``inst`` (the sum of
its phase curves, without the eclipse) at the orbital ``phase`` from the eclipse
(``t = t_secondary + phase P``; 0 at the eclipse, +-0.5 at the transit).
```

#### `JaxModel.phase_curve_parameters(pv, inst, planet)`

```text
Derived quantities of the kelp and Hu et al. phase curves of ``planet`` in
``inst``: ``{'<model>_<quantity>': value}``: kelp's homogeneous reflection
(``kelp_Ag``, ``kelp_q``, ``kelp_Ab``: geometric albedo, integral phase function and
spherical albedo), its inhomogeneous reflection (``kelpinh_g``, ``kelpinh_q``,
``kelpinh_Ab``), Hu et al.'s model (``hu_r0``, ``hu_r1``: reflectivities, ``hu_xi1``,
``hu_xi2``: the low-reflectivity band, degrees, with ``tcond``; ``hu_Ag``) and Hu et al.'s
reflection (``hurefl_Ag``, ``hurefl_Ab``); Lambertian (``lambert_Ab = 3/2 A_g``).
```

#### `JaxModel.geometry(pv, inst, n)`

```text
Orbit of planet number ``n`` in the model of dataset ``inst``: ``P``, ``t0``,
``p``, ``a``, ``b``, ``inc`` (deg), ``ecc``, ``w`` (deg), ``t_secondary`` (fitted,
or from ``t0`` and the orbit as batman computes it).
```

#### `JaxModel.derived_samples(post)`

```text
Derived parameters of posterior samples (``{name: array}``, with fixed values
from the priors), as juliet adds them to its posteriors: the transit times
``T_p<i>_<inst>_<n> = t0 + n P + dt`` of ``dt_`` priors, and ``P_`` and ``t0_`` of
``T_`` priors.
```

### `osiris.distributions.PriorSet(priors, softplus=None)`

```text
The free and fixed parameters of a fit, with their priors.

Parameters
----------
priors : dict
    juliet priors ``{name: {'distribution': ..., 'hyperparameters': ...}}``
    (as :func:`osiris.priors.normalise_priors` returns them). The order
    of the free parameters is the order of this dict, as in juliet.
softplus : dict or None
    ``{name: scale}``: log-normal or log-uniform parameters sampled through
    ``x = lo + scale * softplus(z)`` (``lo``: 0, or the lower limit of a
    log-uniform prior) instead of the log transform. Linear for
    ``x >> scale`` and logarithmic below, so linear constraints on sums of
    many such parameters (eclipse-map pixels) are not curved valleys in
    ``z``. The prior density is the same; only the sampled coordinate changes.
```

### `osiris.samplers.run_sampler(model, sampler, checkpoint=None, **options)`

```text
Sample the posterior of a :class:`~osiris.models.JaxModel`.

Parameters
----------
model : JaxModel
sampler : str
    ``'blackjax-nuts'``, ``'numpyro-nuts'`` (NUTS), ``'blackjax-nss'``
    (nested slice sampling: posterior and evidence ``lnZ``) or ``'blackjax-smc'``
    (adaptive tempered sequential Monte Carlo: posterior and ``lnZ``).
**options
    ``nchains`` (4), ``nwarmup`` (1000), ``nsamples`` (1000 per chain),
    ``seed`` (0), ``target_accept`` (0.9), ``max_tree_depth`` (10),
    ``dense_mass`` (True), ``chain_method`` (``'vectorized'``: all
    chains in one vmapped computation; ``'sequential'``), ``init``
    (``'map'``, ``'prior'``, a dict ``{name: value}`` or an array of
    parameter values), ``nstart`` (8 optimiser starts), ``progress``.
    ``blackjax-nss``: ``nlive`` (500), ``num_delete`` (nlive / 10
    replaced per step), ``num_inner_steps`` (5 x dimension slice steps
    per new point), ``dlogz`` (0.01), ``max_steps``, ``nsamples``
    (posterior draws; default the effective sample size), ``seed``,
    ``progress``. ``blackjax-smc``: ``nparticles`` (4000, split into
    ``ngroups`` (4) independent runs of 1000, whose spread gives ``lnZerr``),
    ``target_ess`` (0.9: each temperature keeps 90% of the effective sample
    size), ``inner_kernel`` (``'nuts'`` or ``'hmc'``), ``num_mcmc_steps`` (10
    moves per temperature), ``max_tree_depth`` (6, NUTS),
    ``num_integration_steps`` (10, HMC), ``target_accept`` (0.65, tunes the
    step size), ``max_steps`` (1000), ``nsamples`` (posterior draws; default
    ``nparticles``), ``seed``, ``progress``. All: ``checkpoint_every`` (600 s;
    None: no checkpoints).
checkpoint : str or None
    Folder of the checkpoint (:mod:`.checkpoint`): an unfinished run
    saved there with the same options is continued, and this run saves
    its state every ``checkpoint_every`` seconds and on Ctrl-C. The file
    stays after the run (``osiris.fit`` removes it once the results
    are saved; ``Checkpoint.remove`` otherwise). None (default): none.

Returns
-------
:class:`~osiris.results.JaxResults`
```

### `osiris.results.JaxResults(sampler, names, samples, loglike, stats, settings=None, start=None, timing=None, lnZ=None, lnZerr=None, keep=None)`

```text
Posterior draws of a JAX fit (chains of NUTS; one resampled set for nested sampling).

Attributes
----------
sampler : str
names : list of str
    Free parameters (juliet's order).
samples : ndarray
    ``(nchains, ndraws, ndim)`` parameter values.
loglike : ndarray
    ``(nchains, ndraws)`` log-likelihood of every draw.
stats : dict
    Per-draw sampler statistics (``logdensity``, ``diverging``,
    ``num_steps``, ``accept``) and ``step_size`` per chain.
settings, start, timing : dict
    Sampler options, starting point record (``map``: the maximum a
    posteriori parameters) and run times (s).
keep : ndarray or None
    ``(nchains, ndraws)`` booleans: the draws that are part of the posterior (None:
    all). Set by fits that drop draws after sampling (planet maps with
    ``positive='reject'``). ``posteriors`` and :meth:`flat` return only these;
    ``samples`` and the convergence diagnostics keep the full chains.
```

#### `JaxResults.posteriors` (property)

```text
juliet's posterior dict: ``posterior_samples`` (flattened chains, kept draws),
``lnZ``.
```

#### `JaxResults.flat()`

```text
``(x, loglike)``: the posterior draws (``(n, ndim)``, only the kept ones) and their
log-likelihoods.
```

#### `JaxResults.diagnostics()`

```text
Convergence of every free parameter: mean, sd, R-hat, bulk and tail ESS.

R-hat is the rank-normalised split R-hat and the ESS the bulk and
tail effective sample sizes of Vehtari et al. (2021); aim for
R-hat < 1.01 and ESS > 400. The table meta holds the number of
divergent transitions, of draws at the maximum tree depth, the mean
acceptance rate, the step sizes and the run times.
```

#### `JaxResults.report(tab=None)`

```text
One-paragraph account of the run, with warnings where convergence is doubtful.
```

#### `JaxResults.save(folder)`

```text
Write ``posteriors.npz`` and ``sampler_diagnostics.ecsv``.
```

#### `JaxResults.load(folder)`

```text
(no docstring)
```
