# How the model is built

This page puts the pieces together: how osiris builds the model of each instrument from
your priors, and the likelihood it samples. The models are juliet's, so a juliet user can
read this page as a reminder; differences are noted.

## Light curves

For each light-curve instrument the model is built in layers.

**1. The planets.** Each planet `p<n>` (any planet with `b_p<n>` or `r1_p<n>`
priors) contributes a model $P_n(t)$ that is 1 out of transit and eclipse:

- a **transit**, if limb-darkening priors (`q1_`, `u1_`, `c1_`) name the instrument;
- an **eclipse**, if an `fp_` prior applies to it: $1 + f_p\,v(t)$ for an eclipse
  alone, with $v$ the visible fraction of the planet's disk, and
  $T(t)\,[1 + f_p\,(v(t) - 1)]$ with a transit $T(t)$ (flat outside the eclipse);
- a **phase curve**, if its priors are there: the planet's flux $F(t)$ relative to the
  star (sinusoidal, Cowan & Agol, Lambertian, kelp or Hu et al.; they add up), seen
  through the eclipse: $T(t)\,[1 + F(t)\,v(t)]$;
- or a **planet map** in place of the eclipse and phase curve ({doc}`06_eclipse_maps`).

{doc}`05_eclipses_phase_curves` has the details. The planets add up:

$$
M(t) = 1 + \sum_n \left[P_n(t) - 1\right].
$$

**2. Dilution and flux offset.** With the dilution factor $D$ (`mdilution_`, 1 for none)
and the flux offset $m$ (`mflux_`):

$$
M_D(t) = \frac{D\,M(t) + 1 - D}{1 + D\,m}.
$$

**3. Linear model.** With regressors $x_i$ and coefficients $\theta_i$ (`theta<i>_`):
$M_D(t) + \sum_i \theta_i x_i(t)$.

**4. Ramp and functions of your own.** An exponential ramp (`rampamp_`, `ramptau_`
priors) always multiplies; a non-linear function $f$ of your own multiplies or adds:

$$
m(t) = \left[M_D(t) + \textstyle\sum_i \theta_i x_i(t)\right] R(t) \times f
\quad\text{or}\quad
\left[M_D(t) + \textstyle\sum_i \theta_i x_i(t)\right] R(t) + f,
$$

with $R(t) = 1 + \sum_k A_k\,e^{-(t - t_\mathrm{first})/\tau_k}$.

**5. Noise.** The errors $\sigma_i$ get the jitter $\sigma_w$ (`sigma_w_`, in ppm) in
quadrature. Without a GP the log-likelihood is Gaussian:

$$
\ln L = -\frac{1}{2}\sum_i\left[\frac{(y_i - m_i)^2}{\sigma_i^2 + \sigma_w^2}
+ \ln\!\left(2\pi(\sigma_i^2 + \sigma_w^2)\right)\right].
$$

With `GP_` priors, the residuals $y - m$ are modelled by a GP with
$\sigma_i^2 + \sigma_w^2$ on its diagonal ({doc}`04_gps`).

## Radial velocities

For an RV instrument the model is the instrument's offset $\mu$ (`mu_`), the trend, the
Keplerians of the planets with `K_` priors, the linear model, and an optional function of
your own:

$$
v(t) = \mu + c_0 + c_1 (t - t_a) + c_2 (t - t_a)^2 + \sum_n V_n(t)
+ \sum_i \theta_i x_i(t),
$$

with $c_0, c_1, c_2$ the priors `rv_intercept`, `rv_slope`, `rv_quad` (zero without
them) and $t_a$ the option `ta` (default: the middle of the RV times). A function of
your own is then added to $v(t)$ or multiplies it. The Keplerian is
radvel's, with `t0` the time of transit (conjunction) and omega the argument of
periastron of the star's orbit, as in juliet. The jitter (in the units of the RVs) and
GPs work as for light curves.

## Several datasets

The total log-likelihood is the sum over all instruments, plus your
`extra_loglikelihood` term if there is one ({doc}`10_ttvs_and_functions`). Parameters
with the same name are the same parameter wherever they appear, which is how joint fits
and shared parameters work.

## Rejected parameter values

Where juliet rejects a model, osiris gives a log-likelihood of $-\infty$: impact
parameters with $b > 1 + p$, an eccentricity above `ecclim`, planets whose periods do not
increase with their number (which removes label switching), and parameters outside the
range of a physical phase-curve model.

## The posterior

The posterior is the prior times the likelihood. The samplers work on unconstrained
coordinates $z$: each parameter is a fixed function of its own $z$ (a logistic map onto
the bounds of a uniform prior, an exponential for a positive one, a linear map for a
normal one), and the density of $z$ includes the Jacobian, so the posterior of the
parameters is exactly prior times likelihood. NUTS then samples $z$ in coordinates
whitened by the Laplace approximation at the posterior maximum
({doc}`07_samplers_evidence`).

## Supersampling

Long exposures smear the transit. As in juliet,

```python
dataset = osiris.load(..., lc_instrument_supersamp=['K2'], lc_n_supersamp=[20],
                      lc_exptime_supersamp=[0.0204])        # exposure time in days
```

computes the planet model at `n` times within each exposure and averages them.
Phase curves are evaluated at the central times.
