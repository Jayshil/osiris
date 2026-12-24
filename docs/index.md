# osiris

**Light-curve and radial-velocity fits of exoplanets in JAX, with a front end that
works like [juliet](https://juliet.readthedocs.io).**

osiris fits transits, secondary eclipses, phase curves, eclipse maps and radial
velocities, alone or together, with Gaussian processes and systematics models.
Models, likelihoods and samplers are written in [JAX](https://docs.jax.dev): they are
compiled, differentiable, and run on CPUs and GPUs. Gradients make the No-U-Turn sampler
possible, which samples the posterior of a typical transit fit in under a minute on a
laptop.

If you know juliet, you know osiris: data are dicts keyed by instrument, priors use
juliet's parameter names, and a fit is two calls.

```python
import osiris

dataset = osiris.load(priors=priors, t_lc={'TESS': t}, y_lc={'TESS': f},
                      yerr_lc={'TESS': e}, out_folder='my_fit')
results = dataset.fit(sampler='blackjax-nuts')

results.summary()                                              # table of parameters
model, upper, lower = results.lc.evaluate('TESS', return_err=True)
results.plots().phase_folded_lc()
```

::::{grid} 1 2 2 2
:gutter: 3

:::{grid-item-card} {octicon}`download` Installation
:link: install
:link-type: doc

`pip install osiris-exo`, and JAX's GPU build if you have a GPU.
:::

:::{grid-item-card} {octicon}`rocket` Quickstart
:link: quickstart
:link-type: doc

A complete fit in five minutes: data, priors, the fit and its results.
:::

:::{grid-item-card} {octicon}`book` User guide
:link: user_guide/index
:link-type: doc

Every model, prior, sampler and result, topic by topic.
:::

:::{grid-item-card} {octicon}`mortar-board` Tutorials
:link: tutorials/index
:link-type: doc

Worked notebooks on synthetic data: transits, RVs, GPs, phase curves, eclipse maps,
model comparison and more.
:::
::::

## What osiris fits

**Models.** Transits with seven limb-darkening laws (linear, quadratic, square-root,
logarithmic, exponential, power-2, non-linear), any number of planets, supersampling,
dilution; secondary eclipses with light-travel delay; sinusoidal, Cowan & Agol,
Lambertian, kelp (reflection and thermal emission) and Hu et al. (2015) phase curves;
eclipse maps (pixel maps or eigenmaps, kept positive); transit-timing variations;
Keplerian radial velocities with trends.

**Noise and systematics.** Jitter terms, linear models, exponential ramps, Gaussian
processes on light curves and radial velocities (celerite and george kernels, computed
exactly, with hyperparameters shareable across instruments), and functions and
likelihood terms of your own.

**Samplers.** The No-U-Turn sampler (blackjax or numpyro) in coordinates whitened at the
posterior maximum; nested slice sampling and adaptive tempered sequential Monte Carlo
(blackjax) for the Bayesian evidence; importance-sampling evidence and BIC from any fit;
checkpoints, resume and extension of finished runs; many fits of one model at once with {func}`osiris.fit_many`.

**Results.** juliet's `posteriors` dict and `evaluate`, a summary with derived
quantities, convergence reports, noise and residual tables, and plots of full models,
phase-folded light curves and RVs, GPs, noise against bin size, corner plots and maps.

The models are tested against juliet, batman, catwoman, radvel, celerite, george, kelp and
dynesty.

```{note}
osiris is named after HD 209458 b, nicknamed "Osiris". The package is not related to the
OSIRIS instruments on Keck and on the GTC.
```

```{toctree}
:hidden:
:caption: Getting started

install
quickstart
juliet
```

```{toctree}
:hidden:
:caption: User guide

user_guide/index
```

```{toctree}
:hidden:
:caption: Tutorials

tutorials/index
```

```{toctree}
:hidden:
:caption: Reference

api/index
development
```
