# osiris

Light-curve and radial-velocity fits in JAX, with a front end that works like
[juliet](https://github.com/nespinoza/juliet): data as dicts keyed by
instrument, priors with juliet's parameter names, and `load` / `fit`.

```python
import osiris

priors = {'P_p1': ('normal', [3.21, 0.01]), 't0_p1': ('normal', [2460000.3, 0.01]),
          'p_p1': ('uniform', [0.05, 0.2]), 'b_p1': ('uniform', [0., 1.]),
          'a_p1': ('uniform', [3., 20.]), 'ecc_p1': ('fixed', 0.), 'omega_p1': ('fixed', 90.),
          'q1_TESS': ('uniform', [0., 1.]), 'q2_TESS': ('uniform', [0., 1.])}
try:
    dataset = osiris.load(priors=priors, t_lc={'TESS': t}, y_lc={'TESS': f}, yerr_lc={'TESS': e})
except osiris.MissingPriorError as err:      # every missing prior at once, with suggestions
    priors.update(err.suggested)
dataset = osiris.load(priors=priors, t_lc={'TESS': t}, y_lc={'TESS': f}, yerr_lc={'TESS': e},
                      out_folder='fit')
results = dataset.fit(sampler='blackjax-nuts')

results.summary()                                    # parameters, derived quantities
model, up, lo = results.lc.evaluate('TESS', return_err=True)   # juliet's evaluate
results.plots().full_model_lc()
```

**Models:** transits (linear, quadratic, square-root, logarithmic,
exponential, power-2 and non-linear limb darkening), asymmetric (catwoman)
transits with different morning and evening limbs, eclipses, sinusoidal,
Cowan & Agol, Lambertian, kelp (reflection and thermal) and Hu et al. (2015)
phase curves, light-travel delay, supersampling, dilution, any
number of planets, eclipse maps (pixels or eigenmaps, positive maps),
transit-timing variations, Keplerian radial velocities with trends, linear
models, exponential ramps, GPs on light curves and RVs (celerite and george
kernels, exact, with hyperparameters shareable across instruments), and
functions and likelihood terms of your own.

**Samplers:** NUTS (blackjax, numpyro) in coordinates whitened at the
posterior maximum; nested slice sampling and adaptive tempered SMC (blackjax)
for the evidence;
importance-sampling evidence and BIC from any fit; checkpoints, resume and extension of finished runs;
CPUs and GPUs; many fits of one model at once with `osiris.fit_many` (one
compilation, vmapped on a GPU; e.g. the bins of a spectrum) and a speed
benchmark (`python -m osiris.benchmark`).

**Results:** juliet's `posteriors` dict and `evaluate`, a summary with derived
quantities, convergence reports, noise and residual tables, and plots of full
models, phase-folded light curves and RVs, GPs, noise against bin size, corner
plots and maps.

**Forward models:** `osiris.load` with times only and every prior fixed, then
`dataset.generate_forward_model()`: the model a fit would use, at any times, with
GP draws and white noise for simulated data (`noise=True`).

Named after HD 209458 b ("Osiris"). This package is not related to the OSIRIS
instruments on Keck and on the GTC.

## Documentation

The documentation is written for Read the Docs and built with Sphinx from
[`docs/`](https://github.com/Jayshil/osiris/tree/main/docs) (`pip install -e ".[docs]"`, then
`sphinx-build -b html docs docs/_build/html`). On GitHub, start from:

- [User guide](https://github.com/Jayshil/osiris/blob/main/docs/user_guide/index.md): data and priors, the model, transits,
  radial velocities, joint fits, GPs, eclipses and phase curves, eclipse maps, TTVs
  and functions of your own, results, samplers and evidence, checkpoints, GPUs and
  many fits at once, every parameter name, troubleshooting.
- [Tutorials](https://github.com/Jayshil/osiris/blob/main/docs/tutorials/index.md): notebooks on synthetic data, with their outputs.
- [Coming from juliet](https://github.com/Jayshil/osiris/blob/main/docs/juliet.md): what is the same and what differs.
- [Examples](https://github.com/Jayshil/osiris/blob/main/examples/README.md): the tutorials as scripts, a few minutes each.

## Install

```bash
conda create -n osiris python=3.13
conda activate osiris
pip install "osiris-exo[plots]"
```

osiris needs Python 3.12 or later. The package is
[`osiris-exo`](https://pypi.org/project/osiris-exo/) on PyPI (`osiris` there is another
project); import it as `import osiris`. For GPUs also `pip install "jax[cuda12]"`.
To work on the code, install a clone with `pip install -e ".[plots,test]"` (`test` adds
the reference packages).

**Status:** first release (0.1.0). The models and samplers come from the
JAX back end of [jstark](https://github.com/Jayshil/jstark) and are tested
against juliet, batman, catwoman, radvel, celerite, george and dynesty.

## Tests

```bash
pytest                 # quick tests (about 12 minutes)
pytest -m slow         # sampler runs (about 20 minutes)
pytest -m ''           # everything
```

Tests marked `reference` compare with juliet, batman, catwoman, radvel, celerite,
george and dynesty, and are skipped when those are not installed.

## Licence

GPL-3.0-or-later. Parts of osiris come from [juliet](https://github.com/nespinoza/juliet)
(MIT), [kelp](https://github.com/bmorris3/kelp) (BSD-3) and
[pycheops](https://github.com/pmaxted/pycheops) (GPL-3.0-or-later); their notices are in
[`licenses/`](https://github.com/Jayshil/osiris/tree/main/licenses).
