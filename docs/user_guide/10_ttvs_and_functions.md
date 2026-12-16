# TTVs and functions of your own

Tutorial: {doc}`/tutorials/09_ttvs_and_functions`. Script:
[`examples/08_ttvs_and_your_own_functions.py`](https://github.com/Jayshil/osiris/blob/main/examples/08_ttvs_and_your_own_functions.py).

## Transit-timing variations

As in juliet, one prior per transit, named `<kind>_p<planet>_<instrument>_<n>`,
where `n` is the transit number counted from `t0`:

- `dt_p1_TESS_3`: transit 3 is at `t0_p1 + 3 P_p1 + dt_p1_TESS_3`. `P_p1` and
  `t0_p1` keep their priors.
- `T_p1_TESS_3`: the time of transit 3 itself. `P_p1` and `t0_p1` are then the
  least-squares line through all the `T`'s of the planet (every instrument) and
  must not have priors; at least two different transits are needed.

A planet uses one kind. The points within a quarter period of a transit are
shifted by its `dt`, and the planet's whole model (transit, eclipse, phase
curve, supersampling) is computed at the shifted times. Transits without a TTV
prior stay on the linear ephemeris.

The posteriors gain juliet's derived samples: `T_p1_TESS_3` for `dt` priors,
and `P_p1`, `t0_p1` for `T` priors. They are in `results.posteriors`,
`results.values(...)`, the summary (kind `derived`) and `posteriors.txt`. With
`T` priors, other light curves and the radial velocities use the derived period
and time of transit.

Not available: TTVs with eclipse maps, and with `light_travel_delay=True`.
With TTVs of several planets in one instrument, osiris shifts each planet's
own times (juliet uses the last planet's shifted times for all of them).

## Non-linear functions

A function of your own, per instrument, of a regressor and the parameters:

```python
import jax.numpy as jnp

def sinusoid(x, par):
    return par['amp_TESS'] * jnp.sin(2 * jnp.pi * x / par['per_TESS'])

dataset = osiris.load(priors=priors, ...,
                      non_linear_functions={'TESS': {'function': sinusoid,
                                                     'regressor': t_tess,       # default: the times
                                                     'multiplicative': False}})
```

- `par` is the dict of all parameter values; your function's parameters need
  priors like any other (`amp_TESS` above), and may have any names.
- Write it with `jax.numpy`, not `numpy`: osiris differentiates it. A function
  that cannot be traced raises a `TypeError` that says so.
- It must return one value or one per point.
- Additive by default (as juliet); `multiplicative=True` multiplies the
  deterministic model. For light curves the model is
  `((planet + linear) x ramp) x f` or `... + f`.
- Radial velocities take them too (juliet 2.2.10 reads them for RV instruments
  but does not apply them): after the offset, trend, Keplerians and linear
  model.
- At new times, `evaluate(..., NLregressors=x_new)` gives the regressor there
  (not needed when the regressor is the time).

## Extra log-likelihood terms

A function of the parameter dict that returns a number to add to the
log-likelihood: a constraint from another analysis, a prior on a derived
quantity, ...

```python
G = 6.674e-8

def density(par):          # a spectroscopic stellar density, 1.53 +- 0.1 g/cm^3
    rho = 3 * jnp.pi * par['a_p1'] ** 3 / (G * (par['P_p1'] * 86400.) ** 2)
    return -0.5 * ((rho - 1.53) / 0.1) ** 2

dataset = osiris.load(priors=priors, ..., extra_loglikelihood=density)
```

juliet's form `{'loglikelihood': density}` works too. Like non-linear functions
it must use `jax.numpy`, it is part of the fit's fingerprint, and
`osiris.fit.load(folder, extra_loglikelihood=density)` needs it again.

Note that it is part of the likelihood, not the prior: nested sampling and
`model_comparison` count it in the evidence.
