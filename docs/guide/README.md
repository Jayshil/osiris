# osiris user guide

osiris fits light curves and radial velocities with JAX: models, likelihoods
and samplers are compiled, differentiable and run on CPUs or GPUs. Its front
end follows [juliet](https://juliet.readthedocs.io): data are dicts keyed by
instrument, priors use juliet's parameter names, and a fit is two calls,
`osiris.load(...)` and `dataset.fit(...)`.

The chapters follow the order of juliet's tutorials. Each has a script in
[`examples/`](../../examples) that runs on synthetic data in a few minutes on
a laptop.

1. [Transits](01_transits.md): the basics: data, priors, missing priors,
   the fit, results, models, plots, reloading.
2. [Radial velocities](02_radial_velocities.md)
3. [Joint transit and RV fits](03_joint_fits.md)
4. [Gaussian processes](04_gps.md)
5. [Eclipses and phase curves](05_eclipses_phase_curves.md): sinusoidal, Cowan & Agol,
   Lambertian, kelp and Hu et al. (2015) phase curves
6. [Eclipse maps](06_eclipse_maps.md)
7. [Samplers and the evidence](07_samplers_evidence.md)
8. [Checkpoints and output folders](08_checkpoints.md)
9. [GPUs, speed and many fits at once](09_gpu.md)
10. [TTVs and functions of your own](10_ttvs_and_functions.md)

Also: [coming from juliet](juliet.md) (what is the same, what differs, and
what osiris does not have) and the [API reference](../api.md).

## Install

```bash
conda create -n osiris python=3.13
conda activate osiris
pip install -e ".[plots]"        # from a clone of the repository
```

For a GPU, also `pip install "jax[cuda12]"` (see [chapter 9](09_gpu.md)).

Import osiris before you trace any JAX function of your own: importing it
switches JAX to double precision, which full BJD times and ppm-level signals
need.

## The shape of a fit

```python
import osiris

dataset = osiris.load(priors=priors, t_lc=times, y_lc=fluxes, yerr_lc=errors,
                      out_folder='my_fit')
results = dataset.fit(sampler='blackjax-nuts')

results.summary()                         # table of parameters (also saved)
results.values('p_p1')                    # posterior samples of one parameter
model = results.lc.evaluate('TESS')       # juliet's evaluate
results.plots().full_model_lc()           # figures

results = osiris.fit.load('my_fit')       # later, without the dataset
```

Three samplers: `'blackjax-nuts'` (default) and `'numpyro-nuts'` (the
No-U-Turn sampler: gradients, fast, no evidence) and `'blackjax-nss'`
(nested slice sampling: the evidence `ln Z`). See [chapter 7](07_samplers_evidence.md).
