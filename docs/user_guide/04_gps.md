# Gaussian processes

Tutorial: {doc}`/tutorials/04_gaussian_processes`. Script:
[`examples/04_gaussian_processes.py`](https://github.com/Jayshil/osiris/blob/main/examples/04_gaussian_processes.py),
a transit with stellar variability, and RVs from two spectrographs with one
activity GP whose hyperparameters they share.

## A GP per instrument

Give the GP's input (its regressor) per instrument, and the `GP_` priors; as in
juliet, the names of the priors choose the kernel:

```python
priors.update({'GP_sigma_TESS': ('loguniform', [1e-5, 1e-2]),
               'GP_rho_TESS': ('loguniform', [1e-3, 1.])})
dataset = osiris.load(priors=priors, t_lc=..., y_lc=..., yerr_lc=...,
                      GP_regressors_lc={'TESS': t_lc})
```

| priors `GP_<...>_<instrument>` | kernel | |
| --- | --- | --- |
| `sigma`, `rho` | Matern-3/2 (celerite) | exact (juliet uses celerite's eps = 0.01 approximation) |
| `sigma`, `timescale` | exponential (celerite) | as juliet: `sigma` is a variance and `timescale` a rate (1/day) |
| `sigma`, `timescale`, `rho` | exponential x Matern (celerite) | |
| `S0`, `Q`, `omega0` | simple harmonic oscillator (celerite) | |
| `S0`, `Q`, `rho` | SHO with `omega0 = 2 pi / rho` | osiris only |
| `S01`, `Q1`, `rho1`, `S02`, `Q2`, `rho2` | two SHOs | osiris only; draws relabelled so that `rho1 < rho2` |
| `B`, `C`, `L`, `Prot` | quasi-periodic (celerite) | |
| `sigma`, `Q0`, `period`, `f`, `dQ` | double SHO (celerite2's `RotationTerm`) | oscillations at `period` and `period / 2` |
| `sigma`, `rho`, `S0`, `Q`, `omega0` | Matern + SHO | |
| `sigma`, `alpha0`, `alpha1`, ... | squared exponential (george, any number of regressors) | dense, exact |
| `sigma`, `malpha0`, ... | Matern-3/2 (george) | dense, exact |
| `sigma`, `alpha`, `Gamma`, `Prot` | quasi-periodic (george) | dense, exact |

Amplitudes: celerite kernels in relative flux for light curves; george kernels
(`sigma`) in ppm for light curves; both in the units of the RVs for RV
instruments (as in juliet).

The kernels follow juliet 2.2.11. Older versions of juliet and osiris differ in three of them:

- double SHO: the second oscillation was not at `period / 2` but at a longer period (0.53
  `period` for `Q0 = 1`, `dQ = 5`; 0.63 `period` for `Q0 = dQ = 0.1`);
- squared exponential and Matern-3/2 of george with n regressors: the variance was multiplied
  by n, so `sigma` was smaller by sqrt(n);
- quasi-periodic of george: the kernel used `log(Gamma)`. `Gamma` is now the factor in
  `exp(-Gamma sin²(π Δt / Prot))`; give it the logarithm of an old value, and adapt the prior.

Repeat older fits with these kernels before you compare them with new ones.

The celerite kernels need one sorted regressor and cost O(N): osiris sorts each
instrument by its GP regressor. george kernels take several regressors
(`GP_regressors_lc={'TESS': np.column_stack([x1, x2])}`) and cost O(N³).

When a hyperparameter is missing, `MissingPriorError` suggests broad priors
from the regressor's sampling and span (Matern, exponential, SHO).

## Hyperparameters shared by instruments

Name a hyperparameter after several instruments to make it one parameter for
all of them; each instrument still has its own GP over its own residuals:

```python
priors.update({'GP_sigma_HARPS_ESPRESSO': ('loguniform', [0.1, 50.]),   # m/s
               'GP_rho_HARPS_ESPRESSO': ('loguniform', [1., 100.])})    # days
dataset = osiris.load(priors=priors, t_rv=..., y_rv=..., yerr_rv=...,
                      GP_regressors_rv={'HARPS': t_h, 'ESPRESSO': t_e})
```

Share only some (`GP_sigma_HARPS`, `GP_sigma_ESPRESSO` and
`GP_rho_HARPS_ESPRESSO`), or use groups (`groups={'RV': ['HARPS',
'ESPRESSO']}` and `GP_rho_RV`). The same works for light curves.

One GP over the combined residuals of all instruments (juliet's
`GP_..._lc` / `GP_..._rv` "global" models) is not available.

## Results

```python
model = results.lc.evaluate('TESS')                 # deterministic model + GP
results.lc.model['TESS']['GP']                      # the GP part (juliet's model dict)
results.lc.model['TESS']['deterministic']
model = results.lc.evaluate('TESS', t=t_new, GPregressors=t_new)   # the GP at new times
plots = results.plots()
plots.plot_gp()                                     # GP against its regressor
plots.compute_gp_model('TESS')                      # GP prediction at the posterior medians
```

The GP is conditioned on the residuals of the data (data minus the
deterministic model) of every posterior draw; the band of `plot_gp` is its
spread over the draws. A GP with a long timescale is degenerate with the flux
offset `mflux_` (`mu_` for RVs): both move the level, so the GP's level alone is
uncertain while their sum is not. `plot_gp` therefore shifts the GP of every
draw by its offset level minus the median one (`1 / (1 + D mflux)` for light
curves), and the band shows what the data constrain: the GP's shape and the
level together. `plot_gp(with_offset=False)` shows the GP of the draws alone,
its band widened by that trade-off. The band also includes the GP's own
predictive variance (at the posterior medians): out of transit it usually
dominates (in example 4: 62 ppm, against 8 ppm of spread between the draws).
`gp_variance=False` leaves it out. The jitter `sigma_w` adds to the
errors on the diagonal and is not part of the predicted GP.
