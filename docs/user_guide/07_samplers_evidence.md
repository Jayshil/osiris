# Samplers and the evidence

Tutorial: {doc}`/tutorials/08_model_comparison`. Script:
[`examples/07_samplers_evidence.py`](https://github.com/Jayshil/osiris/blob/main/examples/07_samplers_evidence.py),
does an RV model need a linear trend?

## The samplers

| sampler | what | options (defaults) |
| --- | --- | --- |
| `'blackjax-nuts'` | No-U-Turn sampler (blackjax) | `nchains` (4), `nwarmup` (1000), `nsamples` (1000 per chain), `seed` (0), `target_accept` (0.9), `max_tree_depth` (10), `dense_mass` (None: a dense mass matrix), `chain_method` (`'vectorized'` or `'sequential'`), `init` (`'map'`, `'prior'`, `{name: value}` or an array of values, one row per chain), `nstart` (8), `progress`, `checkpoint_every` (600 s) |
| `'numpyro-nuts'` | the same with numpyro | the same, but `dense_mass=None` is a diagonal mass matrix from 25 free parameters on |
| `'blackjax-nss'` | nested slice sampling (blackjax): posterior and `ln Z` | `nlive` (500; juliet's `n_live_points` works), `num_delete`, `num_inner_steps`, `dlogz` (0.01), `max_steps`, `nsamples`, `seed`, `progress`, `checkpoint_every` |
| `'blackjax-smc'` | adaptive tempered sequential Monte Carlo (blackjax): posterior and `ln Z` | `nparticles` (4000), `ngroups` (4), `target_ess` (0.9), `inner_kernel` (`'nuts'` or `'hmc'`), `num_mcmc_steps` (10), `max_tree_depth` (6), `num_integration_steps` (10, HMC), `target_accept` (0.65), `max_steps` (1000), `nsamples`, `seed`, `progress`, `checkpoint_every` |

All of them sample the same prior as juliet's nested samplers, in unconstrained
coordinates (bounded parameters through a logistic map), so chains never hit a
prior boundary. juliet's sampler options (`dynesty_*`, `nthreads`, ...) raise a
`TypeError`.

## Progress while it runs

With `progress=True` (the default), a fit says what it is doing as it goes:

| sampler | shows |
| --- | --- |
| `blackjax-nuts` | a line for the search of the posterior maximum, then one progress bar for the warmup and one for the draws (all chains, steps per second, time left) |
| `numpyro-nuts` | numpyro's progress bar; with checkpoints, a line after each tenth of the draws |
| `blackjax-nss` | a line every 30 s: steps, `ln Z` and the remaining `dlogz` (the run stops below the `dlogz` option) |
| `blackjax-smc` | a line every 30 s: steps and the tempering exponent beta (the run stops at 1) |

```text
blackjax-nuts: posterior maximum from 8 starts
warmup: 100%|██████████| 1000/1000 [00:17<00:00, 56.9step/s]
sampling: 100%|██████████| 1000/1000 [00:09<00:00, 105.2step/s]
```

The first steps of the warmup include compiling the model, so its time left settles
after a few seconds; the draws are usually faster per step than the warmup. With
chains run one after another (`chain_method='sequential'`), a bar counts the steps of
all chains. `progress=False` turns all of it off.

## The samplers in more detail

**NUTS** starts at the posterior maximum (L-BFGS from the prior centre and
`nstart - 1` prior draws; the best end point is refined in scaled coordinates)
and samples in coordinates whitened by the Laplace approximation there; this makes it fast and robust on correlated transit
parameters. The mass matrix is estimated from the warmup draws: dense (widths and correlations) or
diagonal (widths only), `dense_mass=True` or `False` if you want to choose. It sets how fast
NUTS moves, not the posterior. For fits with many parameters prefer `'blackjax-nuts'`: there
the dense matrix stays close to the previous estimate while the draws are few, which numpyro
does not offer. It does not jump between separated modes: start it in each and
compare their evidence, or narrow the priors with independent information.
A warning that the starting point is not a maximum of the posterior means that the
optimiser failed: try a larger `nstart` or give a good point (`init={name: value}`).
Check `results.report()`: R-hat near 1, enough effective samples, no (or few)
divergences. If only the effective sample size is low, `extend=True` continues the
finished run ({ref}`more-draws`).

**Nested slice sampling** explores the whole prior and gives `ln Z`
(`results.results.lnZ`, `lnZerr`; also in the summary's metadata). It takes
longer than NUTS.

`lnZerr` underestimates how much `ln Z` changes from run to run: on a test
light curve, five seeds scattered by 0.49 against a stated 0.22 (juliet's
dynesty did the same: 0.59 against 0.22). Treat differences in `ln Z` below
about 1 as noise, or run a few seeds (`seed=`) and compare their spread.

**Sequential Monte Carlo** (`blackjax-smc`) moves a cloud of particles from
the prior to the posterior through tempered posteriors (`prior x
likelihood^beta`, beta from 0 to 1), resampling them and moving them with NUTS
at every temperature; the evidence is the product of the steps' mean weights.
All particles move at once (vmapped), so it suits GPUs; on a CPU it is slower
than nested sampling. The particles form `ngroups` independent runs, and
`lnZerr` is their spread: measured, not a formula.

On that test light curve (whose wide log-uniform jitter prior makes it hard
for every sampler), a precise reference from importance sampling (200000
proposals, Pareto k < 0.1) is `ln Z` = 1317.155 +- 0.015. Nested slice sampling
averaged 0.67 below it, dynesty 0.37 below, and SMC runs of 1000 particles
with the default settings 0.14 above (within their scatter). Settings with
fewer particles per group or fewer temperatures (`target_ess` 0.5) came out 1 to
1.7 low: SMC's estimate of `Z` is unbiased but skewed, so a noisy run is
usually low in `ln Z`. Keep the defaults when the evidence matters; the
posteriors agree with every setting.

## Model comparison

```python
mc = results.model_comparison()      # any fit
mc['bic'], mc['aic'], mc['lnl_max']  # ln L_max refined with L-BFGS
mc['lnZ_is'], mc['is_lnZerr']        # ln Z by importance sampling of the posterior draws
mc['is_pareto_k']                    # > 0.7: the IS estimate is unreliable
mc['lnZ_nss'], mc['lnZ_smc']         # for a blackjax-nss or blackjax-smc fit
```

Importance sampling uses a Student-t fit to the NUTS draws as its proposal. It
is accurate for unimodal posteriors and flags banana shapes through Pareto k,
but it cannot see modes the chains missed. Nested sampling has the opposite
weakness: it can underestimate `ln Z` when the likelihood has a narrow
"needle", e.g. a log-uniform jitter prior reaching far below the noise (try
more `num_inner_steps` or `nlive`; tighten the jitter prior). Where the two
estimates agree, trust them; where they do not, find out why before comparing
models.

Fits to compare must use the same data. A folder holds one fit: give each
model and each sampler its own `out_folder`.

## Choosing

- Parameter estimation: NUTS (`blackjax-nuts`). `numpyro-nuts` is the same
  algorithm, useful as a cross-check.
- Model comparison: `blackjax-nss` (fast) or `blackjax-smc` (slower on a CPU,
  more accurate where we could check; on a GPU much faster), checked against
  `model_comparison()` of a NUTS fit; BIC for a quick look. Where two methods
  disagree by more than about 1, find out why before comparing models.
- Several modes that matter (e.g. eclipse-time aliases): nested sampling or
  SMC.
