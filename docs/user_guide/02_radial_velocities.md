# Radial velocities

Tutorial: {doc}`/tutorials/02_radial_velocities`. Script:
[`examples/02_radial_velocities.py`](https://github.com/Jayshil/osiris/blob/main/examples/02_radial_velocities.py),
two planets, two spectrographs, a linear trend.

## Data and priors

```python
dataset = osiris.load(priors=priors,
                      t_rv={'HARPS': t_h, 'ESPRESSO': t_e},
                      y_rv={'HARPS': rv_h, 'ESPRESSO': rv_e},
                      yerr_rv={'HARPS': e_h, 'ESPRESSO': e_e},
                      out_folder='fit_02')
```

or `rvfilename=` (juliet's format). The parameters:

| name | meaning |
| --- | --- |
| `P_p1`, `t0_p1` | period, time of transit (conjunction) |
| `K_p1` | semi-amplitude (units of the RVs) |
| `ecc_p1`, `omega_p1` or `ecosomega_p1`, `esinomega_p1` or `secosomega_p1`, `sesinomega_p1` | the orbit's shape |
| `mu_HARPS` | offset of an instrument |
| `sigma_w_HARPS` | jitter, in the units of the RVs (not ppm) |
| `rv_slope`, `rv_quad`, `rv_intercept` | trend `rv_intercept + rv_slope (t - ta) + rv_quad (t - ta)^2` |
| `theta0_HARPS`, ... | linear model (`linear_regressors_rv`) |

The planets of an RV fit are those with `K_p<n>` priors. As in juliet, periods
must increase with the planet number (draws where they do not are rejected),
which removes the label-switching modes.

The trend is centred on `ta`, a `fit` option; by default the middle of the RV
times (juliet's default is a fixed 2458460). Fix `rv_intercept` to 0 when the
instruments have offsets: the offsets take the constant.

An offset or jitter shared by several instruments is named after all of them
(`sigma_w_HARPS_ESPRESSO`), or after a group (`groups={'ESO': ['HARPS',
'ESPRESSO']}` and `sigma_w_ESO`).

## Fit and results

```python
results = dataset.fit(sampler='blackjax-nuts')
results.summary()                 # with ecc and omega derived from (s)ecosomega/(s)esinomega
results.rv_noise()                # per instrument: rms of residuals, errors, jitter, chi2
results.rv_residuals('HARPS')
```

`results.rv.evaluate` is juliet's:

```python
model = results.rv.evaluate('HARPS', t=t_grid)                 # full model at new times
model, comps = results.rv.evaluate('HARPS', return_components=True)
# comps: 'p1', 'p2' (each Keplerian), 'keplerian' (their sum), 'trend', 'mu',
# and 'lm', 'gp', 'function' where the instrument has them
```

## Plots

```python
plots = results.plots()
plots.plot_rv()            # time series (offsets, linear models, GPs removed) and one folded panel per planet
plots.full_model_rv()      # per instrument, with the full model and residuals
plots.phase_folded_rv()    # per planet, everything else subtracted, binned
```

## Notes

- The Keplerian is radvel's (time of conjunction `t0`, omega of the star's
  orbit as juliet), with a Kepler solver that is converged to machine
  precision.
- Eccentric orbits with `ecosomega`/`esinomega` priors that are uniform imply a
  non-uniform prior on `e`; use `secosomega`/`sesinomega` for a uniform one.
