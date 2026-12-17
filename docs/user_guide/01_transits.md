# Transits

Tutorial: {doc}`/tutorials/01_transit`. Script:
[`examples/01_transit.py`](https://github.com/Jayshil/osiris/blob/main/examples/01_transit.py).

A light curve gets a transit model when limb-darkening priors name its instrument. This
page lists the parameters of a transit and the systematics models that go with it;
{doc}`data_and_priors` covers the data and priors in general and {doc}`results` the
results.

## Parameters

Planet `p1` (`p2`, `p3`, ... for more planets):

| name | meaning |
| --- | --- |
| `P_p1`, `t0_p1` | period (days), time of transit centre (BJD) |
| `p_p1` | radius ratio Rp/R*, one for all instruments; `p_p1_TESS` for one instrument |
| `b_p1` | impact parameter |
| `a_p1` or `rho` | a/R*, or the stellar density (kg/m³) for every planet |
| `ecc_p1`, `omega_p1` | eccentricity, argument of periastron (degrees); or `ecosomega_p1`, `esinomega_p1`; or `secosomega_p1`, `sesinomega_p1` |
| `r1_p1`, `r2_p1` | instead of `b` and `p`: the parametrisation of Espinoza (2018), with the options `pl`, `pu` of `fit` |

Instrument `TESS`:

| name | meaning |
| --- | --- |
| `q1_TESS`, `q2_TESS` | limb darkening (Kipping 2013); `u1_`, `u2_` for the coefficients themselves; `q1_TESS_GB` shares one between instruments |
| `mdilution_TESS` | dilution factor (fixed to 1: none) |
| `mflux_TESS` | flux offset |
| `sigma_w_TESS` | jitter added in quadrature to the errors, in ppm |
| `theta0_TESS`, `theta1_TESS`, ... | coefficients of the linear regressors |

A transit needs `b_p1` (or `r1_p1`): a planet with `p_` or `a_` priors but neither is
reported as a missing prior. With `rho`, every planet's a/R* follows from its period; the
summary gives the derived `a_p1`.

The orbit's shape: `ecc` and `omega` with uniform priors are the simplest choice;
`secosomega` and `sesinomega` with uniform priors on (-1, 1) give a uniform prior on the
eccentricity and sample better for small eccentricities; `ecosomega` and `esinomega`
with uniform priors imply a prior on `ecc` that rises linearly.

## Asymmetric transits (catwoman)

Tutorial: {doc}`/tutorials/11_asymmetric_transits`. Script:
[`examples/10_asymmetric_transit.py`](https://github.com/Jayshil/osiris/blob/main/examples/10_asymmetric_transit.py).

The morning and evening limbs of a planet can have different radii (Espinoza & Jones
2021). As in juliet and [catwoman](https://github.com/KathrynJones1/catwoman) (Jones &
Espinoza 2020), the planet is then two semicircles of radii `p1` and `p2`, joined along a
line through its centre. Give `p1_` and `p2_` priors instead of `p_`:

| name | meaning |
| --- | --- |
| `p1_p1`, `p2_p1` | radii of the two semicircles (Rp/R*); `p1_p1_TESS` for one instrument. `p2_` is looked up with the instrument suffix of `p1_` (as in juliet) |
| `phi_p1` | angle of the line between the semicircles (degrees, -90 to 90). 90 (the suggested value, fixed): the line is perpendicular to the orbit, `p1` is the trailing (evening) limb and `p2` the leading (morning) limb |

```python
priors.update({'p1_p1': ('uniform', [0.05, 0.2]), 'p2_p1': ('uniform', [0.05, 0.2]),
               'phi_p1': ('fixed', 90.)})
```

- `phi` is catwoman's angle, measured from the direction of motion on the sky and
  corrected for the motion along the orbit as catwoman does. `(p1, p2, phi)` and `(p2,
  p1, phi ± 180)` are the same planet; osiris refuses `phi` priors beyond [-90, 90] and
  rejects draws outside it, which removes that ambiguity. With `phi` free, the radii
  are no longer tied to a given limb: fix it unless you want to fit the projected spin
  angle.
- The time of transit is degenerate with the difference between the limbs: a planet with
  a larger evening limb looks like a symmetric planet transiting a little later (Espinoza
  & Jones 2021). Give `t0_p1` a prior from other transits (seconds) or fix it; with a
  loose `t0` prior the limb depths are anticorrelated and their difference is not
  measured (in the example, a 2100 ppm difference was absorbed by a 48 s shift of `t0`).
  For the same reason, compare with a circular planet by the evidence (`lnZ`), which
  includes the `t0` prior, not by the BIC, which does not
  ([`examples/10_asymmetric_transit.py`](https://github.com/Jayshil/osiris/blob/main/examples/10_asymmetric_transit.py)).
- As in juliet, draws with `b > 1 + min(p1, p2)` are rejected; `r1`/`r2` cannot be used
  with `p1`/`p2`, nor `p_` for the same planet and instrument.
- Every limb-darkening law, supersampling, TTVs, several planets, dilution, GPs, and
  {doc}`phase curves <05_eclipses_phase_curves>` work as with circular planets. The
  eclipse and the phase curves of such a planet use the circle of the same area,
  `sqrt((p1² + p2²) / 2)`.
- The summary adds Espinoza & Jones's quantities for each pair (in ppm): the depth of each
  limb, `depth1_p1_ppm = p1²/2` and `depth2_p1_ppm = p2²/2`; the total transit depth
  `depth_p1_ppm`, their sum (the depth of the circle of the same area); their difference
  `ddepth_p1_ppm = depth2 - depth1` (Δδ, morning minus evening for `phi = 90`); and
  `dp_p1 = p1 - p2`. The limb depths are strongly correlated: report them with the total,
  or use the posterior samples.

The flux is computed by integrating, over circles about the star's centre, the stellar
intensity times the arc of each circle that the two semicircles cover (in closed form),
with Gauss-Legendre quadrature between the radii where that arc changes form. It agrees
with catwoman to 0.1 ppm for every law (catwoman with a fine integration step), and with
the circular transit to 0.02 ppm when `p1 = p2`. It costs about ten times the quadratic
circular transit (5 ms for the value and gradient of 2000 points on a laptop CPU).

## Limb-darkening laws

`ld_laws='quadratic'` (the default) applies to every instrument. Other laws, per
instrument, with juliet's string or a dict:

```python
dataset = osiris.load(..., ld_laws='TESS-quadratic,NRS1-power-2')
dataset = osiris.load(..., ld_laws={'TESS': 'quadratic', 'NRS1': 'power-2'})
```

| law | priors |
| --- | --- |
| `linear` | `q1_` or `u1_` (the coefficient) |
| `quadratic`, `squareroot`, `logarithmic` | `q1_`, `q2_` (Kipping 2013, as juliet), or the coefficients `u1_`, `u2_` |
| `exponential` | `u1_`, `u2_` |
| `power-2` | `u1_`, `u2_`: the law's `c` and `alpha`, in `1 - c (1 - mu^alpha)` |
| `nonlinear` | `c1_`, `c2_`, `c3_`, `c4_` |

As in juliet, a single `q1_` prior with one law string for all instruments is the linear
law. The quadratic law is analytic; the others are numerical integrals, slower and best
on a GPU.

## Systematics

- **Linear models**: `linear_regressors_lc={'GB': X}` (`X` of shape `(n,)` or `(n, k)`)
  adds `theta0_GB * X[:, 0] + ... + theta{k-1}_GB * X[:, k-1]`. `standardise_lm=True`
  standardises each regressor (mean 0, sd 1).
- **Exponential ramps**: priors `rampamp_GB` and `ramptau_GB` (days) switch on a
  multiplicative `1 + A exp(-(t - t_first) / tau)`; `rampamp1_`, `ramptau1_`,
  `rampamp2_`, ... for several terms ({doc}`05_eclipses_phase_curves`).
- **GPs**: {doc}`04_gps`.
- **Functions of your own**: `non_linear_functions` ({doc}`10_ttvs_and_functions`).
- **Supersampling** of long exposures: `lc_instrument_supersamp=['K2'],
  lc_n_supersamp=[20], lc_exptime_supersamp=[0.0204]` (exposure time in days, as juliet).

{doc}`model` shows how these combine.

## Several instruments

Instruments share any parameter named after all of them; without an instrument in its
name, a planet parameter applies to every instrument:

```python
priors = {
    'p_p1': ('uniform', [0.05, 0.2]),                   # one radius ratio for all
    'p_p1_NRS1': ('uniform', [0.05, 0.2]),              # ... or one for NRS1 alone
    'q1_S14_S41': ('uniform', [0., 1.]),                # limb darkening shared by two sectors
    'q2_S14_S41': ('uniform', [0., 1.]),
}
```

Groups shorten long names: `groups={'TESS': ['S14', 'S41']}` lets `q1_TESS` stand for
`q1_S14_S41`, and per-instrument options given for `'TESS'` go to both.

## The fit

```python
dataset = osiris.load(priors=priors, t_lc=times, y_lc=fluxes, yerr_lc=errors,
                      linear_regressors_lc={'GB': airmass}, out_folder='fit_01')
results = dataset.fit(sampler='blackjax-nuts')
```

NUTS starts from the posterior maximum (L-BFGS from several starts) and samples in
coordinates whitened by the Laplace approximation there, so the defaults (`nchains=4`,
`nwarmup=1000`, `nsamples=1000`) are usually more than enough. Check
`results.report()`; {doc}`results` covers what comes out.

## Models

`results.lc.evaluate` takes juliet's arguments:

```python
model = results.lc.evaluate('TESS')                                    # median full model at the data
model, up, lo = results.lc.evaluate('TESS', return_err=True)           # with its 68% band
model, comps = results.lc.evaluate('TESS', return_components=True)     # planets, lm, gp, ...
transit = results.lc.evaluate('TESS', t=t_new, evaluate_transit=True)  # planet only, at new times
model = results.lc.evaluate('GB', t=t_new, LMregressors=X_new)         # systematics need their regressors
samples, model = results.lc.evaluate('TESS', return_samples=True, nsamples=200)
```

`parameter_values={name: value}` evaluates other values than the posterior draws.
`evaluate_transit=True` gives the planet model with dilution and flux offset, without
linear models, GPs, ramps or functions of your own.

## Plots

```python
plots = results.plots()                 # models of 1000 posterior draws, computed once
plots.full_model_lc(save=True)          # data, model, residuals per instrument
plots.phase_folded_lc()                 # detrended and folded: transit, eclipse, phase curve
plots.plot_fake_allan_deviation()       # residual rms against bin size
plots.plot_corner()                     # needs the corner package
```
