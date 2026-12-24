# Troubleshooting

Common errors, warnings and surprises, and what to do about them.

## Errors when loading

**`MissingPriorError: N prior(s) missing`.** osiris adds no priors. The error lists
every missing one with the reason and, for nuisance parameters, a suggestion; check
them and `priors.update(err.suggested)` ({doc}`data_and_priors`). It also lists other
problems in the priors (a ramp amplitude without its timescale, GP priors that match no
kernel, too many `theta` coefficients).

**`TypeError: load(): ... is a juliet option that osiris does not take`.** juliet's
`starting_point`, `matern_eps` and `george_hodlr` have no osiris equivalent; the message
says what to do instead ({doc}`/juliet`).

**`NotImplementedError`.** Models osiris does not have: global GPs (`GP_..._lc`, `GP_..._rv`: give each
instrument its own GP, with shared hyperparameters), TTVs with planet maps or with
`light_travel_delay=True`.

**An `fp_` prior is refused as unused.** A physical phase curve (Lambertian, kelp,
Hu et al.) alone gives the eclipse depth itself; `fp_` is needed only with a sinusoidal
or Cowan & Agol phase curve.

**Instrument-name errors.** Names are letters and digits, starting with a letter, and
cannot be one of the words in parameter names ({doc}`parameters`).

## Warnings when loading

**"... no limb-darkening prior names X, so no transit is fitted to it".** Right for data
that only cover an eclipse; otherwise add `q1_X`, `q2_X`.

**Priors of instruments that are not in the data.** Usually a typo in an instrument
name: the prior would otherwise be silently unused.

**Non-finite points dropped.** Points with a NaN or infinite time, value, error or
regressor are left out; `dataset.index_lc[inst]` gives the positions of the points kept.

## Errors when fitting

**`RuntimeError: ... holds a different fit`.** A folder holds one fit. The data,
regressors, priors or model options changed since the fit in that folder was made. Use
another `out_folder`, or `overwrite=True` to delete the old fit's files
({doc}`08_checkpoints`).

**`RuntimeError: ... holds a finished ... run`.** The folder has the finished run of another
sampler. Give each sampler its own `out_folder`, or pass `overwrite=True` to delete the
earlier run.

**`TypeError: A function of yours ... converts JAX arrays to NumPy`.** A non-linear
function or `extra_loglikelihood` uses `numpy` (or `float()`, `if` on a parameter, ...).
Write it with `jax.numpy` (`import jax.numpy as jnp`; `jnp.exp`, `jnp.where`, ...).

**`TypeError: ... juliet sampler options`.** `dynesty_*`, `nthreads`, ... belong to
juliet's samplers; see {doc}`07_samplers_evidence` for osiris's options.

**`RuntimeError: The log-likelihood is -inf at the prior centre and at all prior
draws`.** No starting point has a finite likelihood: e.g. `b > 1 + p` everywhere, an
eccentricity prior above `ecclim`, periods of several planets that never increase with
the planet number, or a function of yours that returns NaN.

**`RuntimeError` about an unfinished run or a checkpoint.** The folder holds an
interrupted run with other sampler options, or written by other package versions. Run
with the same options to resume, or `overwrite=True` to start again.

**`RuntimeError: ... holds a finished run without its sampler state`.** `extend=True` on a
run of an earlier osiris version: {ref}`more-draws` shows how to continue it.

## The fit runs, but...

**Changed sampler options have no effect.** A folder with a finished fit of the same
data, priors and model options is loaded, whatever the sampler options (`nsamples`,
`nchains`, ...); a warning names the options that differ from those of the run. For more draws, pass `extend=True` with the new total `nsamples`
({ref}`more-draws`); for other changes, delete the folder or pass `overwrite=True` to
sample again.

**A low effective sample size, with R-hat below 1.01.** The run only needs more draws:
`dataset.fit(..., nsamples=4000, extend=True)` continues it up to 4000 draws per chain
({ref}`more-draws`).

**R-hat above 1.01.** Run again and longer (`nwarmup`, `nsamples`) or with more chains.
Persistent disagreement between chains means several
modes: NUTS does not jump between them. Typical cases are eclipse times uncertain by more
than an eclipse duration, and period aliases. Narrow the priors with independent
information, or use nested sampling or SMC, which explore the whole prior.

**Divergent transitions.** The step size cannot follow the posterior somewhere,
typically a funnel: a log-uniform jitter prior reaching far below the noise, or a GP
amplitude near zero. Raise `target_accept` (e.g. 0.95), narrow the jitter prior, or fix
the jitter when the errors are reliable.

**Many draws at the maximum tree depth.** Very long trajectories: a badly scaled or
nearly degenerate posterior. Check for parameters the data do not constrain (e.g. a
ramp timescale running to the top of its prior, degenerate with a linear trend).

**Few draws kept with `positive='reject'`.** Most posterior maps are negative
somewhere. Run longer chains, or use fewer eigenmaps or a lower `lmax`
({doc}`06_eclipse_maps`).

**The evidence from nested sampling and from importance sampling disagree.** See
{doc}`07_samplers_evidence`. Wide log-uniform jitter priors make nested sampling
underestimate $\ln Z$; a Pareto $k$ above 0.7 makes importance sampling unreliable.

## Speed and precision

**The first call is slow.** Each model is compiled by JAX on first use (seconds, up to a
minute for maps); later calls are fast. A reloaded fit compiles again.

**Wrong results from your own JAX code.** osiris switches JAX to double precision when
it is imported. Code traced before `import osiris` runs in single precision, which loses
full BJD times. Import osiris first.

**No speed-up on a GPU.** osiris computes in double precision, in which consumer GPUs
are slow. Small fits (a few hundred RVs) gain little on any GPU; long light curves, many
chains, maps and `fit_many` gain the most ({doc}`09_gpu`).

**Many fits at once on a CPU.** One JAX process keeps about 2.7 cores busy. Run a few
processes (`fit_many(..., nproc=2)`), not one per core.
