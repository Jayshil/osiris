# Coming from juliet

osiris reads juliet's inputs and gives juliet's outputs: the same parameter
names, prior distributions and file formats, `load` and `fit` with juliet's
arguments, `results.posteriors`, `results.lc.evaluate` / `results.rv.evaluate`
with juliet's arguments, and a `posteriors.txt` laid out as `posteriors.dat`.
osiris follows juliet 2.2.11, which corrected three GP kernels, the quantiles of an even number
of draws and the binning of the plots; earlier juliet versions differ there ({doc}`user_guide/04_gps`).
Its models agree with juliet's to 0.1 ppm for transits with quadratic limb
darkening (the test suite compares them at prior draws).

```python
# juliet
dataset = juliet.load(priors=priors, t_lc=t, y_lc=f, yerr_lc=e, out_folder='fit')
results = dataset.fit(sampler='dynesty')
# osiris
dataset = osiris.load(priors=priors, t_lc=t, y_lc=f, yerr_lc=e, out_folder='fit')
results = dataset.fit(sampler='blackjax-nuts')     # or 'blackjax-nss', 'blackjax-smc' for ln Z
```

## What differs

| | juliet | osiris |
| --- | --- | --- |
| samplers | dynesty, MultiNest, UltraNest, emcee, zeus | NUTS (blackjax, numpyro), nested slice sampling and adaptive tempered SMC (blackjax); juliet's sampler options raise a `TypeError` |
| missing priors | an error at the first missing name, or a default | `MissingPriorError` listing all of them, with suggestions (`err.suggested`) |
| missing `fp_` of an eclipse | 100 ppm | an error |
| normalisation | none | none (`standardise_lm=True` standardises linear regressors on request) |
| RV trend reference `ta` | 2458460 | the middle of the RV times (`ta=` in `fit` sets it) |
| ramps | non-linear functions | also `rampamp_`/`ramptau_` priors |
| Matern GP | celerite's eps = 0.01 approximation | exact Matern-3/2 |
| george GPs | approximate HODLR solver | exact |
| catwoman transits (`p1_`, `p2_`, `phi_`) | catwoman, its integration step fixed at juliet's initial radii (about 1 ppm elsewhere) | osiris's own integral, to 0.1 ppm of catwoman with a fine step; `phi` beyond [-90, 90] refused or rejected |
| catwoman with an eclipse or phase curve | not available | the eclipse and phase curves use the circle of the same area as the two semicircles |
| catwoman at mid-transit | catwoman 1.1.0 is off by up to ~500 ppm within ~1e-7 R* of the conjunction (b > 0, phi ≠ 90; a data point exactly at t0) | exact there |
| non-linear functions of RV instruments | read, not applied (2.2.10) | applied |
| TTVs of several planets in one instrument | the last planet's shifted times for all | each planet's own times |
| `T_` TTV priors | `P_`/`t0_` priors still needed elsewhere | `P_`, `t0_` derived for every dataset; priors on them refused |
| a folder with earlier results | reused without checking that they match | loaded if data, priors and model options match; otherwise refused (`overwrite=True` deletes them) |
| reloading | `juliet.fit` on the folder | `osiris.fit.load(folder)` |
| functions of your own | NumPy | `jax.numpy` |
| `starting_point`, `matern_eps`, `george_hodlr` | options | not taken (`TypeError` explains) |
| kelp filters, stellar temperature | `kelp_filt_wav`, `kelp_filt_trans`, `stellar_teff` options of `fit` | `filters=` of `load` (metres), a `teff` prior |
| kelp thermal integral | kelp's grid, `kelp_ntheta`, `kelp_nphi` (75 x 5: 1e-3 of the peak) | Gauss-Legendre quadrature (1e-7), no options |
| kelp inhomogeneous normalisation | maximum over the data's phases | maximum over the orbit |
| kelp interpolation knots | `kelp_*_interpolation_knots` | not taken: the thermal model is computed on a fixed grid of 512 phases over the orbit and interpolated to the data (cubic Hermite); the reflection models are evaluated at every data phase |
| `fp_` with a physical phase curve alone | optional, unused | refused as unused: the model gives the eclipse depth |
| Lambertian with supersampling | fails (batman's true anomaly has the supersampled length) | at the central times, as the other phase curves |

## Not available

- One GP over the combined residuals of all instruments (`GP_..._lc`,
  `GP_..._rv`): give each instrument its own GP, with hyperparameters shared
  by naming several instruments.
- dynesty-specific results (`results.posteriors['dynesty_output']`, ...).

## What is new

NUTS with whitened coordinates, sequential Monte Carlo, checkpoints and resume, eclipse maps,
two-SHO and SHO-rho kernels, log-normal priors, exponential ramps, shared GP
hyperparameters, importance-sampling evidence and BIC
(`model_comparison`), `summary` with derived quantities, `noise`,
`residuals`, RV plots, GPU support, and many fits at once (`osiris.fit_many`).
