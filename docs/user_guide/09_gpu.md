# GPUs and speed

## GPUs

osiris is JAX code: install JAX's GPU build and the same scripts run on the GPU.

```bash
pip install "jax[cuda12]"
python -c "import jax; print(jax.devices())"    # should list the GPU
```

Volta GPUs (V100) need CUDA 12 (CUDA 13 dropped them). `JAX_PLATFORMS=cpu`
forces the CPU.

osiris computes in double precision (full BJDs and ppm signals need it).
Data-centre GPUs (V100, A100, H100) are fast in double precision; consumer GPUs
are much slower in it, and may be no faster than a CPU.

What gains most on a GPU: many chains (`nchains=8` or more with
`chain_method='vectorized'`, the default, which runs them as one batch), long
light curves, supersampling, non-quadratic limb-darkening laws (numerical
integrals), eclipse maps, and dense (george) GPs. Small RV fits gain little.

## Where the time goes

- **Compilation.** The first likelihood call of a model is compiled (seconds to
  a minute for maps); later calls are fast. A reloaded fit compiles again.
- **Starting points.** L-BFGS from `nstart` (8) starts, a refinement of the best one,
  then the Laplace approximation from differences of the gradient; `nstart=2` is enough for well-behaved fits.
- **Warmup.** NUTS adapts its step size and mass matrix during `nwarmup`.
  Thanks to the whitening, 500 warmup steps are usually enough.
- **Cost per step.** Grows with the number of points times supersampling, and
  with the number of leapfrog steps per draw; `results.report()` counts the
  draws that hit `max_tree_depth`, which often means a badly scaled or
  multimodal posterior.

## Many fits at once

Tutorial: {doc}`/tutorials/10_many_fits`.

The wavelength bins of a spectrum, a planet in many sectors, injection and
recovery tests: many fits of one model, with different data. `osiris.fit_many`
fits them together:

```python
datasets = [osiris.load(priors=bin_priors(i), t_lc={'NRS1': t}, y_lc={'NRS1': flux[:, i]},
                        yerr_lc={'NRS1': err[:, i]}, out_folder=f'bins/bin{i:03d}')
            for i in range(nbins)]
fits = osiris.fit_many(datasets)               # a list of osiris.fit (or a dict, for a dict)
depths = [np.median(f.values('p_p1')) for f in fits]
```

Each fit is the same as `dataset.fit(...)` would give: its own folder, files,
results and reloading (an identical finished fit is loaded, not run again).
With `'blackjax-nuts'`, the fits that share a *structure* (the same
instruments, free and fixed parameter names, prior types, systematics and model
options; the data, the prior ranges and the fixed values may differ) share one
compiled program:

- **One compilation** for all of them instead of one per fit.
- **On a GPU**, `batch` fits (default up to 32) are vmapped and run at once,
  each with its own step size and mass matrix.
- **On a CPU**, `batch=1` by default: vmapped fits move in lockstep, every
  step costing the largest NUTS tree of all of them, and the CPU computes
  lanes one after the other, so batching only adds that cost. The fits run one
  after the other in the one compiled program.
- Eigenmap fits share a structure only with the same eigenbasis: give every
  dataset an `EigenMap` with the same `set_basis(...)` (e.g. that of a
  white-light fit). Otherwise each fit computes its own basis and gets its own
  compiled program.
- Datasets of different lengths are padded to the longest; padded points leave
  the likelihood exactly (`tests/test_batch.py` checks this for light curves,
  RVs, white noise and GPs).
- A fit's random keys come from `seed` and its position in the list, so its
  draws do not depend on the other fits run with it.
- No checkpoints while sampling: each fit is saved as soon as its call is done,
  so an interruption loses at most the fits of that call. Run it again and the
  saved ones are loaded.
- A fit that fails (no finite starting point, say) is returned as the exception
  in its place, with a warning; the others go on.

Other samplers run the fits one after the other, as `dataset.fit` would.
`nproc=2` (or a few) shares the fits among worker processes on a CPU (every
dataset then needs an `out_folder`, and your own functions must be defined at
module level so the workers can import them).

## Benchmark

```bash
python -m osiris.benchmark --quick              # minutes
python -m osiris.benchmark                      # gradient, fit and many-fit timings
python -m osiris.benchmark --tests many --nfits 256 --batches 1,32,256
```

It times the log density and gradient for light curves of increasing length,
a complete fit per sampler and `fit_many` for several batch sizes, all on
synthetic data, and saves the timings with the device and package versions to
`osiris_benchmark/benchmark_<backend>.json`.

## CPUs

One JAX process keeps about 2.7 cores busy, and its thread pool cannot be
limited from Python. When you run several fits at once, run a few processes
(each needs about 1-1.5 GB of memory), not one per core.

Plots and `evaluate` compute models of many draws at once, in chunks of about
2 million values, so memory stays bounded on long light curves.
