# Data and priors

Every osiris fit starts with {class}`osiris.load`: the data, the priors and the model
settings. This page covers what all fits share; the pages that follow cover each kind of
model.

## Data as arrays

Data are dicts keyed by instrument name.

**Light curves**: times (BJD, days), relative fluxes and their errors.

```python
dataset = osiris.load(priors=priors,
                      t_lc={'TESS': t_tess, 'GB': t_gb},
                      y_lc={'TESS': f_tess, 'GB': f_gb},
                      yerr_lc={'TESS': e_tess, 'GB': e_gb})
```

Normalise each light curve to about 1 out of transit yourself: osiris does not
normalise anything (the flux offset `mflux_` absorbs a small difference).

**Radial velocities**: times, velocities and errors, in any unit (m/s or km/s); the
semi-amplitudes, offsets, jitters and GP amplitudes of an RV fit are in that unit.

```python
dataset = osiris.load(priors=priors, t_rv={'HARPS': t}, y_rv={'HARPS': rv},
                      yerr_rv={'HARPS': err})
```

Both kinds can go into one `load` ({doc}`03_joint_fits`). Points with a non-finite time,
value, error or regressor are dropped with a warning.

### Instrument names

Instrument names are letters and digits, starting with a letter (`TESS`, `NRS1`,
`HARPS`). osiris splits parameter names on `_`, as juliet does, so a name cannot contain
`_`, and it cannot be one of the words used in parameter names (`p`, `b`, `fp`, `mu`,
`GP`, ...). An instrument is either a light curve or an RV instrument.

### Regressors

Systematics models take regressors per instrument:

| argument | what |
| --- | --- |
| `linear_regressors_lc`, `linear_regressors_rv` | `{instrument: (n,) or (n, k) array}`: a linear model with coefficients `theta0_<inst>`, ..., `theta{k-1}_<inst>` |
| `GP_regressors_lc`, `GP_regressors_rv` | `{instrument: array}`: the inputs of the instrument's GP ({doc}`04_gps`) |
| `non_linear_functions` | `{instrument: {'function': f, 'regressor': x}}`: a function of your own ({doc}`10_ttvs_and_functions`) |

`standardise_lm=True` standardises each linear regressor (mean 0, standard deviation
1), which helps the samplers when regressors have very different scales. The means and
standard deviations are kept, and `evaluate(..., LMregressors=...)` applies them at new
points.

## Data from files

juliet's text files work too:

| argument | file |
| --- | --- |
| `lcfilename`, `rvfilename` | one point per line: `time value error instrument [regressors]`; extra columns are linear regressors |
| `priorfile` | one prior per line: `name distribution hyperparameters`, e.g. `P_p1 normal 4.05,0.001` |
| `GPlceparamfile`, `GPrveparamfile` | `x1 [x2 ...] instrument` per line: GP regressors |
| `LMlceparamfile`, `LMrveparamfile` | `x1 [x2 ...] instrument` per line: linear regressors |
| `input_folder` | a folder of an earlier osiris or juliet fit (`lc.txt` or `lc.dat`, `priors.txt` or `priors.dat`, regressor files) |

Arguments given explicitly take precedence over the files of `input_folder`. With an
`out_folder`, osiris writes its inputs there in these formats, with every number to full
precision, so `osiris.load(input_folder=...)` rebuilds the same dataset.

## Priors

A dict from parameter names to `(distribution, hyperparameters)`:

```python
priors = {
    'P_p1': ('normal', [3.21, 0.01]),
    'p_p1': ('uniform', [0.05, 0.2]),
    'sigma_w_TESS': ('loguniform', [1., 1000.]),
    'ecc_p1': ('fixed', 0.),
}
```

juliet's dict form (`{'P_p1': {'distribution': 'normal', 'hyperparameters': [3.21,
0.01]}}`) and juliet prior files (`priors='priors.dat'` or `priorfile=`) work too. A
number is a fixed value: `'ecc_p1': 0.` is `('fixed', 0.)`.

| distribution | hyperparameters | |
| --- | --- | --- |
| `uniform` | `a, b` | uniform on (a, b) |
| `loguniform` (or `jeffreys`) | `a, b` | log-uniform on (a, b) |
| `normal` | `mu, sigma` | normal |
| `truncatednormal` | `mu, sigma, a, b` | normal truncated to (a, b) |
| `beta` | `a, b` | beta distribution on (0, 1) |
| `exponential` | `a` | gamma distribution with shape `a` and scale 1 (as juliet) |
| `modjeffreys` | `turn, hi` | density proportional to 1 / (x + turn) on (0, hi) |
| `lognormal` | `mean, sd` | log-normal with this mean and standard deviation of x (not in juliet) |
| `fixed` | `value` | not sampled |

These are the distributions juliet's nested samplers draw from, so an osiris fit samples
the same prior as a juliet fit. The samplers work in unconstrained coordinates: bounded
parameters are mapped from the real line with a logistic function, positive ones with an
exponential, and normal ones linearly. Chains therefore never hit a prior boundary.

The names of all parameters are listed in {doc}`parameters`.

### Shared parameters

A parameter named after several instruments is one parameter for all of them:
`p_p1_TESS_GB` is a radius ratio shared by `TESS` and `GB` (only), `q1_K1_K2` a limb
darkening shared by `K1` and `K2`. Without an instrument, a planet parameter applies to
every instrument: `p_p1` is one radius ratio for all light curves.

### Groups

Groups give a short name to a set of instruments:

```python
dataset = osiris.load(priors=priors, ..., groups={'TESS': ['S14', 'S41', 'S54']})
```

In prior names a group is one parameter shared by its instruments (`q1_TESS` stands for
`q1_S14_S41_S54`), and per-instrument options given for the group (limb-darkening laws,
supersampling, filters) go to each of its instruments.

## Missing priors

osiris adds no priors of its own. `osiris.load` builds the model once and checks that
every parameter it needs has a prior. If any are missing, it raises a
{class}`~osiris.priors.MissingPriorError` that lists **all** of them, each with the reason
and, where a broad default exists, a suggested prior:

```python
try:
    dataset = osiris.load(priors=priors, t_lc=times, y_lc=fluxes, yerr_lc=errors)
except osiris.MissingPriorError as err:
    print(err)
    priors.update(err.suggested)
```

```text
3 prior(s) missing (osiris adds none; suggestions where a broad default exists, also in error.suggested):
  mdilution_TESS  ('fixed', 1)   [dilution of TESS (fixed 1: no dilution)]
  mflux_TESS      ('normal', [0, 0.1])   [flux offset of TESS]
  sigma_w_TESS    ('loguniform', [0.1, 10000])   [jitter of TESS, ppm]
```

Suggestions exist for nuisance parameters: dilution, flux offsets and jitters, linear
coefficients, RV offsets and jitters (from the spread of the data), GP hyperparameters
(from the regressor's sampling and span), ramps, limb darkening (uniform `q1`, `q2`), a
circular orbit, and the eclipse time. Astrophysical parameters (period, radius ratio,
semi-amplitude, ...) get none: those priors are yours. Check the suggestions before you
take them.

The same error lists other problems found at the same time: a ramp amplitude without its
timescale, GP priors that match no kernel, linear coefficients without regressors.
Priors of instruments that are not in the data give a warning, so a typo in an
instrument name does not go unnoticed.

## What each instrument gets

As in juliet, the priors decide the model of each light curve: limb-darkening priors give
a transit, an `fp_` prior an eclipse, phase-curve priors a phase curve, `GP_` priors a
GP, ramp priors a ramp. `dataset.models` shows what each instrument got:

```python
>>> dataset.models
{'TESS': {'transit': True, 'eclipse': False, 'phasecurve': False, 'ld': True, 'map': False}}
```

## Model options

Some settings are options of `fit` rather than priors, as in juliet:

| option | default | |
| --- | --- | --- |
| `light_travel_delay` | `False` | delay eclipses and phase curves by the light travel time across the orbit (needs `stellar_radius`) |
| `stellar_radius` | | R*/R☉, for the light-travel delay |
| `ecclim` | 1 | largest eccentricity allowed |
| `pl`, `pu` | 0, 1 | limits of the radius ratio in the `r1`/`r2` parametrisation (Espinoza 2018) |
| `ta` | middle of the RV times | reference time of the RV trend |

They are part of the fit's fingerprint ({doc}`08_checkpoints`).
