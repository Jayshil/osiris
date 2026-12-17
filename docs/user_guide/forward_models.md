# Forward models and simulated data

A forward model is the model of a fit with every parameter fixed, at times you choose:
to see what a planet and its instruments would look like, plan observations, or simulate
data for an injection-recovery test. osiris computes it with the same code its fits use,
so the model you simulate with is exactly the model you will fit.

## The dataset

Give `osiris.load` the times of each instrument and **no** `y_lc` / `y_rv`. Every prior
must be fixed: `('fixed', value)`, or simply a number.

```python
import numpy as np
import osiris

priors = {
    'P_p1': 3.21, 't0_p1': 2460000.12, 'a_p1': 9.5, 'b_p1': 0.35, 'p_p1': 0.11,
    'ecc_p1': 0., 'omega_p1': 90., 'K_p1': 25.,
    'q1_TESS': 0.35, 'q2_TESS': 0.3,
    'mdilution_TESS': 1., 'mflux_TESS': 0., 'sigma_w_TESS': 150.,         # ppm
    'theta0_TESS': 4e-4,                                                   # linear model
    'GP_sigma_TESS': 2e-4, 'GP_rho_TESS': 0.3,                             # Matern GP
    'mu_HARPS': 0., 'sigma_w_HARPS': 1.5,
}

dataset = osiris.load(priors=priors,
                      t_lc={'TESS': t_tess}, yerr_lc={'TESS': np.full(t_tess.size, 300e-6)},
                      linear_regressors_lc={'TESS': x}, GP_regressors_lc={'TESS': t_tess},
                      t_rv={'HARPS': t_harps}, yerr_rv={'HARPS': np.full(t_harps.size, 2.)})

model = dataset.generate_forward_model()       # {'TESS': array, 'HARPS': array}
```

The priors decide the model of each instrument exactly as for a fit ({doc}`model`):
limb-darkening priors give a transit, `fp_` an eclipse, `GP_` priors a GP, and so on.
Everything else is given as for a fit: linear and GP regressors, functions of your own,
limb-darkening laws, supersampling, groups, maps and filters. A missing prior raises the
usual {class}`~osiris.priors.MissingPriorError`, here with fixed values as suggestions
(the jitters 0, `mflux` and the linear coefficients 0, `q1`/`q2` 0.5, ...).

The errors `yerr_lc` / `yerr_rv` are optional: they set the white noise of simulated
data (below), and are 0 if not given.

## What comes back

`generate_forward_model()` returns `{instrument: array}`, in the order of the times you
gave. With `return_components=True`, each instrument gets a dict:

| component | |
| --- | --- |
| `model` | the total (deterministic model, plus the GP draw and noise if any) |
| `deterministic` | the model without GP and noise |
| `gp` | the GP draw (instruments with a GP) |
| `noise` | the white noise (with `noise=True`) |
| `transit`, `p1`, `p2`, ... | light curves: the planets (before dilution), and each planet |
| `lm`, `ramp`, `function` | light curves: linear model, ramp, your function |
| `keplerian`, `p1`, ..., `trend`, `mu`, `lm`, `function` | RVs |

These are the names of `results.lc.evaluate(..., return_components=True)` ({doc}`results`).

## GPs and noise

There are no data to condition a GP on, so its part of the forward model is a **random
draw** from the GP with the fixed hyperparameters (zero mean). It is on by default
(`gp=False` leaves it out). `noise=True` adds Gaussian white noise of variance
$\sigma_i^2 + \sigma_w^2$: the errors given to `load` and the jitter (ppm for light curves,
RV units for RVs). The result is simulated data:

```python
sim = dataset.generate_forward_model(noise=True, seed=1)
```

`seed` sets both; each instrument has its own random stream. A GP draw at new times (below)
is a new realisation, not the continuation of one at other times.

## Injection and recovery

Simulate with fixed values, then fit the same model with free priors:

```python
truth = {...}                                          # every parameter fixed
sim = osiris.load(priors=truth, t_lc={'TESS': t}, yerr_lc={'TESS': err})
y = sim.generate_forward_model(noise=True, seed=11)['TESS']

dataset = osiris.load(priors=priors, t_lc={'TESS': t}, y_lc={'TESS': y}, yerr_lc={'TESS': err})
results = dataset.fit()
```

## Other times

`times={instrument: array}` computes the model of some instruments at other times (the
others keep the times given to `load`). Their regressors are then needed at those
times, as for `evaluate`:

```python
fine = np.linspace(t_tess.min(), t_tess.max(), 5000)
model = dataset.generate_forward_model(times={'TESS': fine},
                                       linear_regressors={'TESS': x_fine},
                                       GP_regressors={'TESS': fine})
```

`linear_regressors` are standardised as at `load` (with `standardise_lm=True`);
`non_linear_regressors` are needed for a function of a regressor other than the time;
`yerr` gives the errors at the new times for `noise=True` (needed when `load` had errors
for that instrument). The ramp counts from the first time given to `load`.

## Model options

The model options of `fit` work here too: `light_travel_delay`, `stellar_radius`,
`ecclim`, `pl`, `pu` and `ta`. As in a fit, an eclipse needs a `t_secondary_` value
unless `light_travel_delay=True`, and RV trends are counted from `ta` (default: the
middle of the RV times given to `load`).

```python
model = dataset.generate_forward_model(light_travel_delay=True, stellar_radius=1.1)
```

## What is not allowed

- Free priors: a forward model needs every parameter fixed (the error lists the others).
- `out_folder`, `fit()` and `save()`: there are no data.
- Non-finite times, errors or regressors raise (a fit would leave such points out).
- Parameter values a fit would reject ($b > 1 + p$, an eccentricity above `ecclim`,
  periods not increasing with the planet number, values outside a phase-curve model)
  raise a `ValueError`.
- Eigenmaps need their basis first (`EigenMap.set_basis`): a forward model has no
  reference fit to compute it from.
