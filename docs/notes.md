# osiris: development notes

As of 2026-12-15. What was decided, implemented and measured while building
osiris, for anyone continuing the work. The plan is `docs/osiris_plan.md`
(its section 13 lists the decisions taken with the user); the code and its
docstrings remain the reference for details.

The folder was `Docs/` in the first commits; renamed to `docs/` (as in the
plan) on 2026-12-15.

---

## 1. Source

- jstark reference clone: `~/Documents/Codes/jstark-ref`, checked out at
  `4b13bd29a54c157889592c8f6f48004709e77ca5` (read only, outside osiris).
  Every ported module names its jstark source and commit at the end of its
  docstring.
- jstark's tests are not in the public repository (`/jstark/tests` is in
  jstark's `.gitignore`). The user copied `test_jaxfit.py` and
  `test_emap.py` into the reference clone (`jstark-ref/jstark/tests/`,
  untracked there) on 2026-12-15.
- juliet 2.2.10 (MIT) for front-end conventions: the user's clone in
  `~/Documents/Codes/juliet`, and the installed package in the `osiris` env.

## 2. Environment (D11)

Conda env `osiris`, Python 3.13. Installed with `pip install -e ".[test]"`:
jax 0.12.1, jaxoplanet 0.2.0, blackjax 1.7.1, numpyro 0.22.0, tinygp 0.3.1
(pinned to jstark's tested versions), numpy 2.5.5; test extra: juliet
2.2.10, batman-package 2.5.3, radvel 1.6.9, celerite 0.4.3, george 0.4.4,
dynesty 3.2.0, corner 2.3.0. jstark's env had radvel 1.5.0 and dynesty
3.1.0; check the radvel solver note (plan 12.7) against 1.6.9 when the RV
reference tests are ported.

---

## 3. Phases

### 3.1 Phase 0: scaffold and verbatim move (2026-12-15)

Layout as plan section 5 (`src/osiris/`). Done with two scripts that copy
the jstark files and apply literal replacements, each checked to match
exactly the expected number of times (so nothing is half-ported):

| osiris | jstark source | change |
| --- | --- | --- |
| `distributions.py` | `jaxfit/priors.py` | import of `lognormal_log_parameters` |
| `models/orbit.py`, `planet.py`, `emap.py` | `jaxfit/` | none (docstring path) |
| `models/gp.py` | `jaxfit/gp.py` | `JAX_ONLY_GP` defined here |
| `models/model.py` | `jaxfit/model.py` | imports (`..distributions`, `..maps`, `.systematics`); docstrings and error texts |
| `models/systematics.py` | `fit.py` `ExpRamp`, `NonLinear`, `_describe_function` | unchanged so far |
| `samplers/__init__.py`, `start.py`, `nuts.py`, `nss.py` | `jaxfit/samplers.py` | split, pure move; `SAMPLERS` and `sampler_name` (was `fit.JAX_SAMPLERS`, `jax_sampler_name`) defined in `samplers/__init__.py` |
| `samplers/checkpoint.py` | `jaxfit/checkpoint.py` | file `checkpoint.pkl` |
| `results.py` | `jaxfit/results.py` | files `posteriors.npz`, `sampler_diagnostics.ecsv` (D4) |
| `evidence.py`, `evaluate.py` | `jaxfit/` | imports |
| `maps.py`, `mapplots.py` | `fitting/` | imports (`.models.emap`); docstrings |
| `priors.py` | `fitting/priors.py`, `lightcurve.check_name` | without `build_priors` (D2); prior files read by `io.read_prior_file` |
| `io.py` | juliet `utils.readpriors` | new reader (also skips blank lines, checks the number of hyperparameters, refuses a name given twice) |
| `utils.py` | `fitting/utils.py` subset, `extraction/metrics.p2p_sigma`, `fit.red_noise_beta` | none |
| `style.py` | `plotting.py` | the parts the plots use |

Not moved yet: `plots.py` (Phase 4: needs juliet removed), `batch.py`,
`benchmark.py` (Phase 7), the `BroadbandFit` front end (Phase 1).
`MapCube` stays in `maps.py` (spectroscopic maps: Phase 7 or removal).

`osiris/__init__.py` turns on `jax_enable_x64` before any other import.

Still as in jstark, to change in Phase 1 (plan 3.5, 7): `ExpRamp` reads the
old names (`rampamp`, `ramp2amp`) and takes the number of terms from
`ramps=`; `JaxModel` still adds juliet's 100 ppm for a missing `fp`, raises on
the first missing prior instead of listing all, and needs `C2`/`D2` priors;
`NonLinear` refuses a ramp with an additive function. `priors.py` keeps
`DEFAULT_NUISANCE`, `_gp_defaults` and `_ramp_defaults` only as possible
suggestions in error messages (to decide in Phase 1).

**Checks** (`tests/test_phase0_smoke.py`, 9 tests, 29 s; 8 quick ones 3 s):
float64; prior densities against scipy (rel. 1e-10) and transform round
trips; prior-file round trip; instrument names; sampler names; the model of
two instruments (shared `p_p1_A_B`, `q1_A_B`, a linear regressor on A, a
ramp on B) against a direct NumPy evaluation (1e-15) and the Gaussian
log-likelihood (rel. 1e-12); gradient against finite differences; the
quadratic transit against batman (< 0.1 ppm); `blackjax-nuts` (2 x 300
draws) recovers the radius ratio with R-hat < 1.05 and no divergences.

Finite differences of full-BJD times: `t0` is ~2.46e6 d and resolved to
~5e-10 d, so a central difference over 1e-8 d is off by a few percent
(seen: AD -19.267, FD -18.84 at a z step of 1e-6). With z steps of 1e-3 and
1e-4 (1e-5 and 1e-6 d) FD agrees with AD to 5e-4 and 2e-4. The test uses
1e-4.

**Ported jstark tests** (2026-12-15). The jstark tests build a
`BroadbandFit` from `LightCurves`. Those that use it only to get the inputs
of a `JaxModel` (`JaxModel.from_fit`) and the matching juliet dataset
(`load_juliet`) are ported now, verbatim (extracted with `ast`, imports
replaced, numbers and tolerances unchanged), on `tests/_jstark_fit.py`: a
test-only copy of `BroadbandFit` up to its data preparation (white light
normalised by its median, standardised linear regressors, sorting by a 1D GP
regressor, and the default nuisance priors of jstark's `build_priors`, so
that the inputs are jstark's). osiris itself still adds no priors (D2).
Phase 1 replaces `_jstark_fit` by `osiris.load`; the tests then give their
nuisance priors explicitly.

- `tests/test_models.py` (from `test_jaxfit.py`): 27 tests, 47 cases with
  the parametrisations. All juliet comparisons (every model configuration,
  all LD laws against juliet and against batman with `max_err=0.01`, every
  GP kernel, RVs with radvel's solver replaced by a converged one,
  light-travel delay), gradients, prior densities, kernels against celerite,
  planet models at any times, sampler options and starts, the `jax.numpy`
  error, the two-SHO fit, and the three checkpoint tests (same draws after a
  crash, a Ctrl-C and for NSS). Adapted: the sampler-name, option and
  `jax.numpy` tests call `run_sampler` instead of `BroadbandFit.fit`; the
  two-SHO fit too; the Ctrl-C test patches `osiris.samplers.nuts._stage`
  (split module); the Keplerian test has jstark's `JulietEvaluator.keplerian`
  (radvel) inline; `test_sho_rho_kernels_setup` keeps its model part (the
  `gp_kernel` defaults and juliet's refusal of the JAX-only kernels were
  jstark front-end features).
- `tests/test_emap.py`: 25 tests, 29 cases. The map model, conventions,
  pixel basis, priors, softplus, map posterior, brightness temperature, disk
  image, uniform-eclipse control, grid positivity, eigen basis, eigenmap
  settings, keep mask, eigenmaps with all components, `scale_map_priors`,
  and the "map and fp priors" error of `test_front_end_and_errors`.

Deferred, with the front end they test (the Phase 1 ones are now in
`tests/test_fit.py`, section 3.2):
- Phase 1: `test_jax_fit_recovers_and_reloads`, the `BroadbandFit.fit` part
  of `test_jax_fit_options_and_errors` (errors before the folder is
  emptied), `test_gp_fit_and_residuals`, `test_radial_velocity_fit`,
  `test_broadband_fit_resumes_checkpoint`, `test_posteriors_text_r1r2` (new
  writer), `test_nested_sampling_evidence_against_dynesty` (with juliet's
  dynesty fit).
- Phase 4: `test_plots_of_jax_fit_match_juliet_with_the_same_draws`.
- Phase 5: `test_front_end_and_errors` (rest),
  `test_map_fit_reload_summary_plots_and_comparison`,
  `test_eigenmap_fit_reference_reload_and_selection`,
  `test_reject_nested_sampling_lnz_matches_nuts_importance_sampling`.
- Phase 7 (or dropped): `test_spectroscopic_fit_with_jax_sampler`,
  `test_default_batch_cap`, `test_batch_padding_is_exact`,
  `test_spectroscopic_fit_batched_nuts`, `test_benchmark_script_runs`,
  `test_batched_bins_independent_and_saved_as_they_finish`,
  `test_spectroscopic_eigenmaps_per_bin`,
  `test_batched_map_bins_match_their_own_models`.
- Dropped: `test_old_lognormal_priors_load_as_mean_sd` (reloads jstark fit
  folders written before log-normal priors took mean and sd; osiris has no
  such folders).

**Result:** all 79 tests pass in the `osiris` env (quick run: 69 in 2 min 5 s,
none skipped, so every reference comparison ran; `-m slow`: 10 in 7 min,
one at a time). The george-kernel cases print NumPy `slogdet`
divide/overflow warnings from the test's own reference solve; the
comparisons pass at 1e-10.

Phase 0 is done.

### 3.2 Phase 1: front end (2026-12-15)

New modules: `load.py` (`osiris.load`), `fit.py` (`osiris.fit`, `fit.load`),
`LCModel`/`RVModel` in `evaluate.py` (`results.lc`, `results.rv`), and the
text I/O in `io.py`. `osiris.load`, `osiris.fit` and `osiris.MissingPriorError`
are exported.

Behaviour changes of plan section 7, as done:
- **Missing priors (D2):** `JaxModel` collects every missing name instead
  of raising on the first (`missing`, `problems`; `strict=False` keeps them
  instead of raising). `MissingPriorError` lists them all, each with its
  reason and a suggested prior where a broad default exists
  (`DEFAULT_NUISANCE`, `_ramp_defaults`, `_gp_defaults` with a Matern
  example for a GP regressor without GP priors, `_rv_defaults` from the RV
  data, `q1`/`q2` uniform(0, 1), `ecc` 0 and `omega` 90 fixed,
  `t_secondary` normal(t0 + P/2, 0.01), `rv_intercept` fixed 0).
  `error.suggested` holds them for the user to merge. Astrophysical
  parameters get no suggestion. Also listed: a GP kernel with a missing
  variable (the only kernel whose variables include the given ones), a
  ramp term without its partner, parameters used by a non-linear function
  without a prior (the function is called once at the prior centres), and
  `b_p<n>` when a planet has `p_`/`fp_`/`a_` priors but no `b_`/`r1_`
  (juliet would ignore them). Problems that are not missing names (ramp
  numbering, extra `theta` priors, GP priors matching no kernel) are listed
  in the same error.
- `load` builds the model once to report missing priors before any fit.
  The `t_secondary` rule depends on a fit option (`light_travel_delay`), so
  it is checked by `fit`, still before the folder is touched.
- **fp (D8):** required; no 100 ppm default.
- **C2/D2:** a missing `C2`/`D2` is 0 inside `JaxModel`.
- **Ramps (D9):** `models.systematics.ramp_terms` finds the terms from the
  priors (`rampamp_X`/`ramptau_X`, or `rampamp1_X`, `ramptau1_X`, ...;
  shared names work). `ramps=` is gone from `JaxModel`.
- **Ramp with a function:** `components` applies `(M + lin) * ramp` and then
  the function, multiplicative or additive. `components` also returns
  `ramp` and `function`; `JaxModel.ramp`, `JaxModel.function` and
  `JaxModel.dilute` evaluate the parts at any inputs.
  `JaxEvaluator.non_linear` returns `(ramp, function, multiplicative)`.
- **No normalisation, no standardisation (D3).** `standardise_lm=True`
  standardises and keeps the means and sds (`lm_stats`, in `fit.json`;
  `evaluate(LMregressors=...)` applies them).
- Non-finite points are dropped with a warning. An instrument with an
  unsorted 1D GP regressor is fitted in the order of that regressor;
  `index_lc[inst]` gives the input positions. `residuals()` sorts by time
  and returns `index`. Models from `evaluate` at the data are in the fitted
  order.
- `_check_eclipse_timing` is gone. New test: a fixed `t_secondary` with free
  `a` and `b` puts the eclipse at `t_secondary` (to 1e-4 d on a 1e-4 d grid).
- **ta (D6):** default middle of the RV times, stored in `fit.json`
  (`model_options`).
- **juliet-only options (D7):** `TypeError` (for `load`:
  `starting_point`, `matern_eps`, `george_hodlr`; for `fit`: `nthreads`,
  `dynesty_*`, ...). `n_live_points` is accepted for `blackjax-nss`.
- **Folder (D4, item 8):** `OSIRIS_FILES` in `fit.py` lists every file;
  `overwrite=True` removes them. A folder "holds a fit" when it has
  `fit.json`: `load` writes the input text files only then not, and a
  folder with only input files is reused. The fingerprint covers data,
  regressors, priors, LD laws, supersampling, RVs, non-linear functions and
  maps (as in jstark) **and the model options** (`ecclim`, `pl`, `pu`, `ta`,
  `light_travel_delay`, `stellar_radius`): jstark left those out, so a refit
  with another `ecclim` silently loaded the old posteriors. Sampler options
  are not compared (as in jstark); a finished run of another sampler is
  replaced.
- `nonlinear.npz` is not written: the function regressors are in
  `inputs.npz` (`<inst>__N`). New files: `rv_noise.ecsv`, `residuals.npz`
  (reserved name).
- Eigenmaps and maps with `positive='reject'` raise `NotImplementedError`
  in `fit` until Phase 5 (they need `_setup_eigenmaps` and the positivity
  handling). Pixel maps with `'pixels'`, `'grid'` or `'none'` go through.

`evaluate` (juliet's signature and return order,
`[samples], median | (median, upper, lower), [components]`):
- bands with juliet's order statistics (`utils.get_quantiles`, ported;
  `quantile_band` for whole arrays);
- components `p<i>` (before dilution), `transit` (`1 + sum(p_i - 1)`) and
  `lm`, plus osiris's `ramp`, `function` and `gp`; RVs `p<i>`, `keplerian`,
  `trend`, `mu`;
- `results.lc.model[inst]` holds `deterministic` and `GP` (and their
  bounds) after an evaluate of a GP instrument, as in juliet;
- `parameter_values` may give single values (one model) or arrays; fixed
  parameters may be given as constant arrays (juliet's posterior dicts);
- differences from juliet: the draws are the same on every call (fixed
  seed); `evaluate_transit=True` leaves out ramps and non-linear functions
  too (juliet keeps the function); new keyword `NLregressors` for a
  non-linear function at other times (its regressor defaults to the time).

`posteriors.txt`: juliet's `writepp`, with juliet's quantiles. Identical text
to `juliet.utils.writepp` for the same draws (test), except that `inc_` is
also given for the `b_` parametrisation and a fixed omega is converted to
radians (juliet uses degrees as radians there; it does not matter for
`ecc = 0`).

juliet findings (2.2.10), worked around in the tests:
- `evaluate_model(..., return_components=True)` fails for RVs with more than
  one RV instrument (its per-planet arrays span all instruments). The test
  compares components on a one-instrument RV dataset.
- After `evaluate_model(t=..., GPregressors=...)`, the GP object of the
  juliet dataset keeps the new inputs, and a later evaluation at the data
  fails. The single-value case is tested against osiris's own array path.
- As in juliet, `q1` alone with a single law string is the linear law, so
  `q2` is not missing then; with laws per instrument it is.

Tests: `tests/test_fit.py`, 21 tests (26 cases):
- priors: all missing names with suggestions; fp and t_secondary; ramp
  rules; the three ramp/function forms against NumPy (1e-14); missing C2/D2
  equal to fixed 0; fixed t_secondary placement; functions through the
  front end (`jax.numpy` TypeError, a parameter without prior, a fit
  without `out_folder`);
- load: non-finite points, GP sorting and `index_lc`, no
  normalisation/standardisation, `standardise_lm`, groups with
  `ld_laws`/supersampling per group, keyword errors, warnings; exact round
  trip of the text files through `input_folder`; juliet's `lc.dat` with LM
  columns;
- `posteriors_to_text` against `juliet.utils.writepp` (identical text);
- errors before the folder is touched;
- `lc.evaluate` against juliet's `evaluate_model` for the same 30 draws
  (transit + linear model + Matern GP): median, band, components,
  `deterministic`/`GP`, at new times and transit-only, all within 2e-8
  (batman's quadratic precision); `rv.evaluate` within 1e-8 m/s (two
  planets, eccentric, trend; radvel with a converged solver);
- fits (`SHORT`: 2 chains x 200): two instruments (shared p, separate LD,
  linear regressor, ramp) recover the truth within 4 sigma with
  blackjax-nuts (quick), numpyro-nuts and blackjax-nss (slow); `fit.load`
  gives identical posteriors and models; an identical refit loads (also
  from `input_folder`); changed priors or model options raise;
  `overwrite=True` reruns. RV-only two planets with all three samplers (NSS
  slow); GP fit and residuals; joint transit + RV (numpyro; `ta` stored);
  checkpoint resume with the same draws through the front end;
  `model_comparison`; NSS lnZ against juliet's dynesty (slow).

The tests in `test_models.py` and `test_emap.py` still build their inputs
with `tests/_jstark_fit.py` (now using the D9 ramp names and the juliet
wrapper `NonLinear` moved there). Moving them onto `osiris.load` is Phase 2
("reference tests through `osiris.load`/`fit`") and Phase 5 (maps).

**Result:** 105 tests. Quick run: 91 passed in 4 min 39 s. Slow: 14 passed
(11 in 8 min 19 s, then the three nested-sampling ones: two-instrument
recovery 223 s, RV 30 s, against dynesty 32 s), one at a time.

Phase 1 is done.

### 3.3 Phase 2: juliet parity through the front end (2026-12-15)

Every model in `tests/test_models.py` is now built by `osiris.load(...)`
and `dataset.model(**options)`; `JaxModel.from_fit` and the stand-in are no
longer used there. juliet's side is built by the new test module
`tests/_juliet_ref.py` (`juliet_dataset`, `juliet_model`, `juliet_values`)
from the osiris dataset itself: the rows osiris keeps, in its order (sorted
by a 1D GP regressor), the expanded group priors, the same laws,
supersampling and model options. juliet's differences are bridged only in
that module:

- phase curves: osiris counts a missing `C2`/`D2` as 0, juliet needs the
  priors, so they are added fixed at 0 for juliet (and their values in each
  draw passed to `generate`);
- ramps: juliet has none, so an instrument's ramp goes into its juliet
  non-linear function (`NonLinear`: ramp times the osiris function, with the
  group aliases).

Test inputs (`_load` in `test_models.py`): the same synthetic white light
as jstark's tests (channels summed, normalised by the median), regressors
by name (`time` = centred times, `dy`, `ds`), linear regressors standardised
with `standardise_lm=True` (jstark's standardisation). Ramp priors are given
explicitly (`_ramp_priors`, the suggested values; D9). The nuisance priors
(`mflux`, `sigma_w`, `mdilution`, `theta`) and, where no GP prior is given,
the GP priors are filled from `MissingPriorError.suggested`; all other
priors are explicit. Check of the port: for the groups + non-linear +
two-term ramp case, the old and new inputs are identical (data, regressors,
ramp times, priors) and so are the log-likelihoods (difference 0.0).

The numbers and tolerances of the jstark tests are kept. Coverage against
juliet (model to 1e-7 relative flux, 1e-5 for the non-polynomial laws, where
juliet's batman step is the limit and batman with `max_err=0.01` is checked
to 3e-7; variances to rounding; log-likelihood within the bound the model
difference explains):

- two visits, linear regressors per instrument, a ramp;
- `rho`, eccentric orbits, quadratic/squareroot/power-2 laws per instrument;
- eclipses with `secosomega`, supersampling;
- transit + eclipse + phase curves (C1/D1/C2, `phaseoffset`), supersampled;
- eclipse with transit, no phase curve;
- two planets, `r1`/`r2` with `pl`/`pu`, `ecosomega`, period ordering,
  priors in any order;
- non-linear functions (multiplicative on time, additive on two
  regressors), groups (`sigma_w_G`), shared `p` and limb darkening, two
  ramp terms;
- linear (q1 only), logarithmic (u1/u2), nonlinear (c1-c4) laws;
- new: free dilution (one factor shared by two instruments), quadratic u1/u2
  shared by two instruments, juliet's limb-darkening string
  (`'X1-quadratic,X2-quadratic,X3-squareroot'`), a shared `mflux`;
- all ten juliet GP kernels (celerite and george), SHO-rho and two SHOs
  against celerite;
- RVs: transiting and RV-only planet, quadratic trend, two instruments;
- light-travel delay (e = 0 and 0.3) with phase curves.

Not compared with juliet: the exponential limb-darkening law (batman stops
its integral short of the limb; checked against batman away from it), the
inclination parametrisation (juliet 2.2.10 has none). TTVs stay in Phase 6
(the test checks the `NotImplementedError` at `osiris.load`).

`test_emap.py` still uses `_jstark_fit.Fit` (Phase 5); the stand-in now
imports `NonLinear` from `_juliet_ref`.

**Result:** 106 tests. Quick run: 92 passed in 4 min 42 s. Slow model tests:
9 passed in 6 min 11 s. `test_emap.py`: 30 passed. pyflakes clean (apart from
the intentional `import osiris` lines).

Phase 2 is done.

### 3.4 Phase 3: RV systematics and shared GP kernels (2026-12-15)

**Model.** RV instruments now take linear models and GPs, through the same
code as light curves:

- `osiris.load` accepts `linear_regressors_rv` and `GP_regressors_rv` (and
  juliet's `LMrveparamfile` / `GPrveparamfile`, `LM_rv_regressors.txt` /
  `GP_rv_regressors.txt` in an `input_folder`). Rows with non-finite values
  are left out and an instrument is sorted by a 1D GP regressor, as for light
  curves (one helper, `load._rows`, does both); `standardise_lm` applies to
  both. The files are written by `save`, the arrays go into `inputs.npz`,
  `fit.json` records them, and the fingerprint includes them.
- `JaxModel.rv_inst_config[inst]`: `mu`, `sigma_w`, `theta` (juliet's
  `theta<i>_<inst>`, names shared by several instruments allowed,
  `_theta_config` shared with light curves), `gp`, `gp_params`, `gp_scale`.
  `rv_components` returns `model` (offset + trend + Keplerians + linear),
  `linear`, `variance` (`err^2 + sigma_w^2`, on the GP diagonal as in
  juliet), `valid`; the likelihood uses the GP where there is one.
  `instrument_config(inst)` serves light-curve datasets and RV instruments;
  `_gp`, `gp_prediction`, `gp_predict` and `relabel` work for both.
- juliet's `sigma_factor`: the george kernels' `sigma` is multiplied by 1e-6
  for light curves (ppm) and by 1 for RVs (`gp.build_kernel(...,
  sigma_factor)`); the celerite kernels have none.
- Missing RV GP priors get Matern suggestions with an amplitude in the units
  of the RVs (`_gp_defaults(..., amp=)`); GP priors without a regressor raise
  (`GP_regressors_rv`).
- osiris extension: `mu_` and `sigma_w_` of RVs may also be named after several
  instruments (juliet needs one per instrument); per-instrument names work as
  in juliet.
- Global GPs (`GP_..._lc`, `GP_..._rv`) still raise `NotImplementedError`
  (out of scope); now tested.

**Results.** `results.rv.evaluate` takes `LMregressors` and `GPregressors` at
new times, returns `lm` and `gp` components, and fills
`results.rv.model[inst]['deterministic'/'GP']` (shared code with
`results.lc`). `rv_residuals` subtracts the full model (with the GP, sorted in
time, `gp` column); `rv_noise` uses the instrument's `mu`/`sigma_w` names.

**Shared hyperparameters (8.2).** No new model code was needed: a `GP_`
prior naming several instruments is one parameter of each instrument's own GP;
groups shorten the names. Documented in the README until the user guide
(Phase 8).

**juliet findings (2.2.10).**

- juliet's Matern kernels use celerite's eps = 0.01 approximation. Over RV
  time spans (timescales of many points) it costs up to 1.5e-3 of lnL and
  6e-3 std(r) in the GP prediction (light curves: 1e-4). osiris's Matern is
  exact (dense check to 1e-13), so the RV reference test compares the Matern
  kernels with the exact covariance (celerite's SHO is exact) and checks
  juliet's distance separately.
- With several draws, `evaluate_model(..., return_components=True)` returns
  the RV `lm` component of every draw instead of its median.
- `evaluate_model(t=...)` with an RV linear model fails (its `LM` array keeps
  the size of the data), so new-time RV evaluation is checked for
  consistency with the evaluation at the data.

**Tests.**

- `test_rv_linear_and_gp_kernels_against_juliet` (reference, all ten juliet
  kernels): two RV instruments, linear models with a coefficient shared by
  both, a GP on one (2D input for `SEKernel`), 30 prior draws: deterministic
  model < 1e-8 m/s, variances to rounding, GP lnL 1e-10 relative and
  predictions 1e-8 std(r) against juliet (george: its exact matrix; Matern:
  exact covariance), total lnL 1e-10.
- `test_shared_gp_hyperparameters`: light curves (shared sigma and rho; only
  rho shared; a group) and RVs (quasi-periodic kernel shared by two
  instruments; a group): one parameter, and the same lnL as separate GPs
  with equal values (1e-12).
- `test_rv_gp_and_linear_evaluate_against_juliet` (reference): `rv.evaluate`
  with a linear model and a QP GP against juliet's (band, components,
  deterministic/GP) to 1e-8; new times; residuals and noise table.
- `test_input_files_round_trip`, `test_load_inputs_and_checks`: RV
  regressor files, sorting by an unsorted GP regressor, errors.
- `test_joint_fit_with_shared_rv_activity_gp` (slow): transit + RVs of two
  instruments with Matern activity (shared sigma and rho, separate
  realisations): one column per shared hyperparameter, R-hat <= 1.025 with
  4 x 1000 draws (2 x 400 gave R-hat 1.07 for b, a and the GP pair), truth
  recovered, reload identical.

**Result:** 119 tests. Quick run: 104 passed in 5 min 13 s. Slow: 15 passed
in 14 min 10 s (one run; the new joint fit 91 s). pyflakes clean apart from
the known `jaxtap` import and the intentional `import osiris` lines.

Phase 3 is done.

### 3.5 Phase 4: plots (2026-12-15)

**Module.** `osiris/plots.py`: `Plots(fit, N=1000)`, returned by
`results.plots(N)`. A port of jstark's `julietPlots` (`fitting/plots.py`,
4b13bd2) on the evaluator only (no juliet), with the same methods and options:
`full_model_lc`, `detrend_data`, `detrend_model`, `phase_folded_lc`
(`highres`, `window`, `pycheops_binning`, `nos_bin_tra`, `nos_bin_pc`,
`one_plot`, `quantile_models`), `plot_gp`, `compute_gp_model`,
`plot_fake_allan_deviation`, `plot_corner` (`planet_only`, `param_list`),
`plot_rv`. Map plots wait for Phase 5; the MapCube plots are left out.

- The models are computed when a plot first needs them (`lc_models`,
  `models_all_ins`, `rv_models` are lazy dicts) and come from
  `JaxEvaluator` with its fixed-seed draws, so all plots use the same draws.
- Kept from jstark: `_bin_data` for windows with few points (now
  `osiris.utils.bin_data`, equal to juliet's), `_robust_ylim`, the eclipse
  phase from the fitted `t_secondary` or else the orbit's (light-travel
  delay), planet-only models without ramps or non-linear functions, and
  `sigma_w` counted once in the GP plots (in the errors, not in the GP).
- jstark's open item fixed: the y-limits of the phase-folded panels now
  include the binned points with their error bars (`_include_ylim`), so a
  low-S/N eclipse is never cut off.
- `osiris.utils.lcbin`: a bin with one point has a NaN error instead of
  `std / sqrt(0)`; this removes the "invalid value encountered in scalar
  divide" warning of `plot_fake_allan_deviation` (checked with
  `-W error`). New: `utils.get_phases`, `utils.bin_data` (juliet's).
- Random draws use a seeded generator, not `np.random.choice`.
- `save=True` needs the fit's `out_folder` (a clear `ValueError` otherwise).

**RV plots (new).**

- `full_model_rv`: per instrument, data minus the offset with the full model
  (Keplerians, trend, linear model, GP), its 68% band or random draws, and
  residuals; errors include the jitter. The model is drawn on a time grid
  (`results.rv.evaluate(t=..., GPregressors=...)`) when the instrument has
  no linear model and its GP (if any) is on time; otherwise at the data, as
  markers with their band (no lines between the points). `highres=True` on
  an instrument that cannot be drawn on a grid raises.
- `phase_folded_rv`: one figure per planet, the data with the offsets, trend,
  linear models, GPs and the other planets subtracted (medians), folded on
  the planet's orbit, with the planet's Keplerian band (per-draw parameters,
  as in `plot_rv`), weighted means in `nbin` equal phase bins, residuals.
- `plot_gp` and `compute_gp_model` take RV instruments: the GP data are the
  RVs minus the median deterministic model, errors with `sigma_w`, units of
  the RVs; no binning (sparse data) and error bars always. Light-curve and
  RV GPs cannot be mixed in one call.
- `plot_rv` now subtracts the linear models and GPs from the time series.
- `plot_fake_allan_deviation` is for light curves only; RV instruments raise
  `ValueError` (decision D13).
- `JaxEvaluator.rv(..., components=True)` also returns `linear`.

**Tests** (`tests/test_plots.py`; the fits are draws near the truth, no
sampling; data from batman or from the osiris model itself):

- Every method runs and saves its figure on a transit with a linear model and
  a Matern GP, eclipses with a ramp, a free dilution, linear models and a GP
  (jstark's plot test), a transit + eclipse + phase curve, two RV planets on
  two instruments (a GP on one, a linear model on the other) and a joint
  transit + RV fit. Checks: the detrended data match the planet-only model
  (ramp, dilution, linear model and GP removed), the planet-only model is
  flat out of eclipse (ptp < 1e-12) and not flat in it, the noise curve is
  finite and raises no warning, binned points inside the y-limits of a
  low-S/N eclipse, the phase-folded RVs leave one Keplerian (std of the
  difference to the true one < 3 m/s), the RV GP data equal data minus the
  median deterministic model, the errors for wrong instruments and planets.
- `test_plot_arrays_match_juliet_with_the_same_draws` (reference): for the
  same 40 draws, the full-model samples of the plots equal juliet's
  `evaluate_model` (< 1e-8), the planet-only samples equal juliet's
  `evaluate_transit` without dilution, offsets and ramp (< 1e-10), the ramp
  equals `1 + A exp(-(t - t_min) / tau)` at the medians (1e-12), and the GP
  prediction of the plots equals celerite's `Matern32Term` (eps 0.01) at the
  medians with `sigma_w` in the errors (mean 1e-6 std, std 1e-6 relative).
- `test_gp_fit_and_residuals` now also plots a fit reloaded with `fit.load`.

**juliet finding.** juliet's `evaluate_transit=True` keeps the instrument's
non-linear function (the ramp of the reference test): the planet-only
reference is a juliet model without it.

**Result:** 127 tests. Quick run: 112 passed in 5 min 45 s. Slow: 15 passed
in 14 min 10 s. pyflakes clean on the new files.

Phase 4 is done.

### 3.6 Phase 5: eclipse mapping through the front end (2026-12-16)

**Eigenmaps and positivity in `fit`** (`osiris/mapfit.py`, a mixin of `fit`;
port of jstark `fit.py` 494-803):

- `EigenMap`s get their basis when the fit starts (`_setup_eigenmaps`), before
  the model is built: at the map's `reference`, or at the posterior maximum of
  the same fit with the uniform-eclipse control map, every harmonic free
  (`eigen_reference`). The basis is stored in `fit.json` (`planet_map` spec)
  and reused by the same fit (same fingerprint; the fingerprint leaves the
  basis out); `fit.load` rebuilds the map with it.
- `select_eigenmap(lmax, ncomp, ...)`: BIC scan over `lmax` and `N`
  (posterior maximum of each, warm-started; `positive='reject'` uses the soft
  wall in the optimiser). Defaults to the fit's model options.
- `positive='reject'` (pixel maps and eigenmaps): after sampling, draws with a
  negative map anywhere on the 2-degree grid leave the posteriors
  (`results.keep`; chains and diagnostics keep every draw). The nested-sampling
  `lnZ` becomes the evidence with the prior restricted to positive maps
  (`lnZ + ln kept - ln prior_positive`, the uncorrected values in
  `results.start['positive']`); `model_comparison` does the same for the
  importance-sampling `lnZ` and refines `ln L_max` on positive maps only.
  `summary().meta['positive_kept']`. Applied once (`_finish`): a reloaded or
  resumed fit keeps the stored mask and corrected `lnZ`.
- `osiris.load` checks the priors of a not-yet-computed eigenmap with a
  placeholder basis (the priors do not depend on it); `dataset.model()` of
  such a map still raises the clear "not computed yet" error.
- The `NotImplementedError` for eigenmaps and `'reject'` is gone.

**Map plots.** `results.plots()` now has `plot_map`, `plot_map_summary`,
`plot_disk`, `plot_hotspot`, `plot_lon_profile`, `plot_eclipse_signal`
(wrappers of `osiris.mapplots` with `save=`; one map posterior of `N` draws
shared by all of them, `Plots.map_posterior`).

**Tests** (`test_emap.py`, now on `osiris.load`; `tests/_jstark_fit.py` deleted):

- The model-level tests build their datasets with `osiris.load` (light curves
  as `t, y, e`; the suggested nuisance priors added); jstark's
  `test_front_end_and_errors` is back in full (pixel priors, model kinds,
  fingerprint, map + fp error, planet tags).
- `test_map_fit_reload_summary_plots_and_comparison`: dipole pixel map, short
  NUTS; hot-spot longitude recovered; `fit.load` gives the same summary; every
  map plot (and `full_model_lc`, `phase_folded_lc`) drawn and saved;
  `model_comparison` (35 s).
- `test_eigenmap_fit_reference_reload_and_selection`: automatic reference
  (b = 0.66 to 1e-9), `positive='reject'` mask, positive map minimum, IS
  `lnZ` = restricted - ln(prior positive), reload (basis, mask, summary), the
  same fit again uses the stored basis (`eigen_reference` patched to fail) and
  loads the results, `select_eigenmap` picks lmax 1 (66 s).
- `test_reject_nested_sampling_lnz_matches_nuts_importance_sampling` (slow):
  NSS 6979.91 +- 0.32 (kept 0.688) against NUTS+IS 6979.62 +- 0.02 (kept
  0.703), prior positive 0.0273 in both (55 s).

**Finding: the NSS lnZ bias of jstark 5.18 shows up here.** With the default
log-uniform jitter prior LU(0.1, 1e4) ppm, NSS gave 6976.82 against NUTS+IS
6978.90 (6 sigma; jstark, on normalised data, 1.5 sigma). Without the map
constraint the same gap (6973.59 +- 0.33 against 6975.63 +- 0.01), so it is
not the positivity correction. More slice steps or live points move NSS
towards IS (60 inner steps: 6974.15; 1000 live: 6974.44). With `sigma_w`
fixed the two agree (no constraint: 6976.69 +- 0.31 against 6976.36;
'reject': above), so the test fixes the jitter. Still an open item (as in
jstark): compare NSS with NUTS+IS before trusting an NSS `lnZ` on fits with
a jitter plateau far below the noise.

Phase 5 is done.

### 3.7 Phase 6: TTVs, `extra_loglikelihood`, RV non-linear functions (2026-12-16)

The user's instruction after Phase 4 ("once it is finished, please also go to
the next phases") was taken as the go-ahead for Phases 6, 8 and the optional
Phase 7 (D10), done in that order so Phase 7 is the easiest to drop.

**TTVs (juliet's `dt_` and `T_` priors).**

- `dt_p<i>_<inst>_<n>`: transit `n` of planet `p<i>` in dataset `inst` is at
  `t0 + n P + dt`. As in juliet, the points within `P/4` of that time get the
  time `t - dt` (in the order of the priors; the last applies where windows
  overlap), and the planet's whole model (transit, eclipse, phase curve;
  supersampled around the shifted times) is computed at the shifted times.
- `T_p<i>_<inst>_<n>`: the transit time itself. `P_p<i>` and `t0_p<i>` are
  the least-squares line through all the `T`'s of the planet (every dataset).
  osiris derives them in `JaxModel.params`, so every part of the model (other
  light curves, RVs, plots) sees them. juliet uses this formula too, but its
  `<nT> - <n><T>` cancels at BJD 2.46e6 (2e-10 d); osiris uses the centred
  form of the same line.
- `fit.posteriors` adds juliet's derived samples: `T_p<i>_<inst>_<n>` for
  `dt_` priors, `P_` and `t0_` for `T_` priors. They are also in
  `posteriors.txt`, `fit.values` and `summary` (kind `derived`).
- Errors: `dt_` and `T_` for one planet; `T_` priors together with `P_`/`t0_`
  priors of that planet; fewer than two different transit numbers; a transit
  number that is not an integer. `NotImplementedError`: TTVs with planet maps,
  and with `light_travel_delay=True` (juliet overwrites the delayed eclipse
  times with the TTV times there).
- Differences from juliet (provisional, for the user's review):
  - With TTVs of several planets in one dataset, juliet uses the shifted times
    of the last planet for all of them (one `dummy_time` array); osiris shifts
    each planet's own times.
  - juliet needs `P_`/`t0_` priors for datasets without `T_` priors of a
    `T_`-parametrised planet (and for RVs); osiris uses the derived values and
    refuses `P_`/`t0_` priors for such a planet.

**`extra_loglikelihood`.** `load(..., extra_loglikelihood=f)`: `f(parameters)`
(`jax.numpy`, all parameter values, group names included) returns a scalar
that is added to the log-likelihood; juliet's `{'loglikelihood': f}` is
accepted. It is checked once at the prior centre (a missing parameter is a
missing prior; a non-scalar is an error), is part of the fingerprint and the
record (`fit.json`), and `fit.load` needs it again (a different function only
warns, as for non-linear functions). juliet adds it in `fit.loglike`, not in
its model class, so the reference is the NumPy sum.

**Non-linear functions of RV instruments.** juliet 2.2.10 reads them for RVs
but never applies them; osiris applies them as for light curves: after the
linear model, additive (default) or multiplicative on the deterministic
model. The regressor defaults to the times and is saved in `inputs.npz`.
`results.rv.evaluate` takes `NLregressors` at new times (needed unless the
regressor is the time) and returns the `function` component; `full_model_rv`
draws the model at the data when the regressor is not the time; `plot_rv`
removes the function (divides it out when multiplicative).

**Tests.**

- `test_models.py`: `test_ttvs_dt_against_juliet` and
  `test_ttvs_transit_times_against_juliet` (two datasets, three transits, one
  dataset supersampled; juliet's model and lnL at 40 prior draws); the TTV
  errors in `test_unsupported_features_raise`.
- `test_extensions.py` (new):
  - RV non-linear functions against NumPy (additive on an activity regressor,
    multiplicative in time), the model and lnL;
  - a fit with an activity term (recovered), `evaluate` at the data and at new
    times, plots, reload;
  - `extra_loglikelihood`: lnL = plain lnL + f at prior draws, juliet's dict,
    errors, a fit pulled by the constraint, reload and fingerprint;
  - TTV fits of light curves simulated from the osiris model with shifts of
    +2.9, -4.3 and +1.7 min, for `dt_` and `T_`: transit times recovered
    (posterior sd < 0.7 min), derived rows, `posteriors.txt`, plots, reload.

**Results.** Quick suite 122 passed (8 min 8 s; one old test still expected
TTVs to raise, updated). Slow suite: 15 passed, and
`test_nested_sampling_evidence_against_dynesty` failed once (NSS 1316.77 +-
0.22 against dynesty 1315.23 +- 0.22) and passed on a rerun: dynesty's
run-to-run scatter, the known intermittent failure of plan 12.4 (NSS is
seeded and unchanged).

Also: the check that user functions are traceable (a clear `TypeError` for
NumPy code) now runs before nested sampling too, and names
`extra_loglikelihood`.

Phase 6 is done.

### 3.8 Phase 8: docs and examples (2026-12-16)

- `README.md` rewritten: a short example, models, samplers, results, links.
- User guide, `docs/guide/` (juliet's tutorial order): README (install, shape of
  a fit), 01 transits, 02 radial velocities, 03 joint fits, 04 GPs, 05 eclipses
  and phase curves, 06 eclipse maps, 07 samplers and evidence, 08 checkpoints
  and folders, 09 GPUs and speed, 10 TTVs and functions of your own, and
  `juliet.md` (differences from juliet, what is not available, what is new).
- API reference `docs/api.md`, generated from the docstrings by
  `docs/make_api.py` (rerun it after changing docstrings).
- `examples/`: eight scripts on synthetic data made with osiris's own model
  functions (`examples/simulate.py`), each run here and its numbers checked
  against the simulation (outputs in `examples/output/`, ignored by git):

  | script | result | time |
  | --- | --- | --- |
  | 01 transit | p 0.1211 +- 0.0007 (0.12), b 0.384 +- 0.032 (0.35), a 9.43 +- 0.11 (9.5) | 50 s |
  | 02 RVs | K1 17.96 +- 0.31 (18), e 0.205 +- 0.015 (0.2), slope 0.050 +- 0.006 | 12 s |
  | 03 joint | rho 1460 +- 130 (1400), K 23.3 +- 0.9 (25) | 3 min (default chains) |
  | 04 GPs | transit + Matern GP; RV K 10.01 +- 0.32 (10) with a shared GP | 1 min 40 s |
  | 05 eclipse/phase curve | fp 1524 +- 22 (1500), 760 +- 25 (800), ramp 1.99e-3 (2e-3) | 2 min 20 s |
  | 06 eigenmap | hot spot 26.4 +- 1.2 deg (25) | 1 min |
  | 07 evidence | NSS -107.34/-96.37, NUTS+IS -107.40/-96.10 (no trend/trend) | 34 s |
  | 08 TTVs | shifts +3.4/-4.2/+1.8 min (+3.0/-4.3/+1.7; the first 2.9 sigma: noise, the lnL at the median exceeds the truth's by 4.9 for 12 parameters), activity 3.35 +- 0.23 (3.5) | 1 min |

  Example 8 fixes P and t0: with dt priors and a free ephemeris the dt's are
  degenerate with t0 and P (low ESS); the guide says to use T priors then.
- Fixes found by running the examples:
  - `phase_folded_lc`: the binned points inside the transit set the y-limits of
    the phase-curve panel (from the Phase 4 `_include_ylim`), squashing the
    phase curve; the panel now ignores |phase| < 0.1, as its model limits do
    (test added to `test_phase_curve_plots`).
  - `plot_gp`: a time regressor is plotted relative to the floor of its first
    value (the axis showed BJDs with a 1e6 offset).
  - The GP band of `plot_gp` can be wide when the GP's level is degenerate
    with `mflux` (example 4): not a bug, explained in the guide.
- Continuous integration: not set up (the plan says only if the user wants
  it); a question for the user.

### 3.9 Phase 7: many fits at once (2026-12-16)

Optional (D10); started on the user's "go to the next phases" (§3.7).

- `osiris/batch.py`: ported from jstark `jstark/fitting/jaxfit/batch.py`
  (4b13bd2). The compiled log density takes `(data, rv_data, hyper, fixed)` as
  arguments; fits are grouped by `structure(model)`, which adds to jstark's key
  the RV instruments and their configuration, the RV data shapes, `ta`, the
  trend, TTVs, softplus scales and functions of your own (by identity).
  Instruments are padded to the longest with a `mask`.
- `JaxModel._log_likelihood`: RV instruments now honour `mask` as light curves
  did (white noise: masked sums; GP: zero residual, variance 1e20 and the
  constant terms of the padded points taken off).
- `osiris.fit_many(datasets, sampler, overwrite, batch, nproc, **options)`
  (`osiris/many.py`): every fit is prepared as `dataset.fit` prepares it (the
  body of `fit.__init__` is now `_prepare` / sample / `_finish`, so the folder
  rules, files and reloading are the same); finished fits are loaded; the rest
  are sampled by `batch.run_batch` (blackjax-nuts) or one after the other
  (other samplers, exactly as `dataset.fit`). Lists or dicts; a failed fit is
  returned as its exception with a warning. `nproc > 1`: spawned workers, each
  with a share of the fits (needs every `out_folder`), results loaded from the
  folders afterwards.
- Eigenmap fits batch only when they share one eigenbasis (the basis arrays are
  part of the structure): give every dataset an `EigenMap` with the same
  `set_basis(...)`, as jstark's spectroscopic fits did. Each with its own
  reference fit gets its own basis and its own compiled program (still correct).
- Decisions taken here (provisional, for the user):
  - No checkpoints inside a batched run: a fit is saved when its call ends (as
    jstark). Rerunning loads the saved fits.
  - A fit's keys come from `seed` and its index in `datasets` (`fold_in`), so
    its draws do not depend on the other fits: checked bit for bit on a CPU for
    fits of equal length. Batched draws are not the draws of `dataset.fit` with
    the same seed (other keys), only the same posterior.
  - `default_batch`: 32 on a GPU, 1 on a CPU (jstark notes 5.17).
- `python -m osiris.benchmark`: ported from jstark's `benchmark.py`; tests
  `gradient`, `fit` (any sampler, NSS included) and `many` (`fit_many` for
  several batch sizes; jstark's `spectrum`). The juliet dynesty reference run
  is left out (no juliet import). Quick run on this Mac (CPU): log density +
  gradient 0.31 ms for 1000 points, 1.1 ms for 10000; a 1000-point fit 33 s;
  4 fits of 500 points 14 s per fit with batch 1 and 15 s with batch 4
  (lockstep, as expected on a CPU).
- Tests (`tests/test_batch.py`):
  - padding exact (rel 1e-10) for light curves and RVs, white noise and GPs;
  - jstark's `test_batched_map_bins_match_their_own_models`, ported: three
    eigenmap fits sharing one basis, one with 40 points fewer near the eclipse
    (shorter occultation window), log densities equal to 1e-8;
  - grouping by structure (lengths and prior ranges may differ; prior types
    and models may not), hyperparameters stacked per fit;
  - draws of a fit identical alone and with others;
  - saving, reloading, skipping finished fits, refusing a changed fit in its
    folder, refusing a shared folder, `evaluate` on a batched fit;
  - (slow) batched against single fits: an LC of 150 and 260 points and an RV
    GP fit; medians within 0.25 sd and 16th/84th percentiles within 0.5 sd. The
    tolerances come from the seed-to-seed scatter of single fits measured here:
    the 16th percentile of b_p1 ranged 0.195-0.233 over three seeds for single
    fits and 0.196-0.233 for batched ones (sd 0.10; skewed towards b = 0);
  - (slow) numpyro-nuts through `fit_many` equals `dataset.fit` exactly;
    `nproc=2` workers save and the parent loads;
  - the benchmark's gradient test runs.
- Docs: guide chapter 9 ("Many fits at once", "Benchmark"), README, API page
  ("Many fits" section).
- Suites after Phase 7: quick 131 passed (+1 map batch test run on its own);
  slow 17 passed, 1 failed: `test_nested_sampling_evidence_against_dynesty`
  (plan 12.4, intermittent). NSS gave lnZ 1316.77 in both runs here; juliet's
  dynesty (not seeded) gave 1315.23 in Phase 6 and 1318.09 now, so the scatter
  is dynesty's, against a tolerance of 4 combined sigma (1.3). (Corrected in
  3.10: both samplers scatter.)

Phase 7 is done.

### 3.10 After the Phase 7 review (2026-12-16)

The user asked to seed dynesty and to show the GP band without the offset.

- Evidence scatter, measured on the test's light curve (400 live points, five
  seeds each): osiris NSS mean lnZ 1316.49, run-to-run sd 0.49; juliet's dynesty
  1316.79, sd 0.59; both state lnZerr 0.22. The samplers agree, and both
  understate their run-to-run scatter by about 2 (my note in 3.9 that the
  scatter was dynesty's was wrong). The test now seeds dynesty
  (`rstate=np.random.default_rng(0)`: 1317.57; NSS seed 0: 1316.77) and passed
  twice in a row. Guide chapter 7 tells users that lnZerr is too small and
  differences below about 1 are noise.
- `plot_gp`: by default (`with_offset=True`) the GP of every draw is shifted by
  that draw's offset level minus the median (`1 / (1 + D mflux)` for light
  curves, `mu` for RVs; `JaxEvaluator.offset_levels`), which removes the
  GP-offset degeneracy from the band. The spread of the draws' GP means is then
  small (example 4: 8 ppm, against 540 ppm before) and leaves out the GP's own
  predictive variance (62 ppm there), so by default (`gp_variance=True`) the band
  adds that variance at the posterior medians (law of total variance): 63 ppm out
  of transit, wider in transit where the GP trades off with the transit. RVs of
  example 4: 4.2 -> 0.71 m/s. `with_offset=False, gp_variance=False` is the old
  band. Test in `test_rv_two_planets_with_gp_plots`.

### 3.11 `blackjax-smc`: adaptive tempered SMC (2026-12-16)

The user asked for blackjax's tempered SMC as a fourth sampler (after agreeing
that NUTS and NSS suffice for now).

- `osiris/samplers/smc.py`: blackjax `adaptive_tempered` kernel, particles from
  the z-prior (as NSS, so lnZ is comparable), inner moves tuned between
  temperatures (mass matrix from the particles' weighted covariance, step size
  towards `target_accept`), one extra move at beta = 1. Registered as
  `'blackjax-smc'` (`SMC_OPTIONS`); results treat it like NSS
  (`JaxResults.resampled`: one set of draws and lnZ); `model_comparison` gives
  `lnZ_smc`; checkpoints like NSS (`max_steps` may change).
- Test problem for every number below: the dynesty test's transit (200 points,
  5 free parameters, `sigma_w` log-uniform 0.1-1e4 ppm against 354 ppm noise).
  **Reference lnZ = 1317.155 +- 0.015**: importance sampling of a 4 x 5000 NUTS
  run with 200000 proposals, two seeds (1317.152, 1317.158), Pareto k 0.01 and
  0.09.

  | method (seeds) | mean lnZ | vs reference | run-to-run sd | stated error |
  | --- | --- | --- | --- | --- |
  | NSS, nlive 400 (5) | 1316.49 | -0.67 | 0.49 | 0.22 |
  | juliet dynesty, 400 live (5) | 1316.79 | -0.37 | 0.59 | 0.22 |
  | SMC 1000, HMC 10 leapfrog (5) | 1315.48 | -1.68 | 0.82 | 0.10 |
  | SMC 1000, HMC, target_ess 0.9 (4) | 1315.85 | -1.31 | 0.48 | |
  | SMC 1000, HMC, 30 moves (4) | 1315.52 | -1.64 | 0.84 | |
  | SMC 4000, HMC (4) | 1316.86 | -0.30 | 1.32 | |
  | SMC 1000, HMC 30 leapfrog (4) | 1315.74 | -1.42 | 0.91 | |
  | SMC 1000, NUTS (4) | 1316.17 | -0.99 | 0.45 | |
  | SMC 1000, NUTS, target_ess 0.9 (4) | 1317.29 | +0.14 | 0.59 | |
  | SMC 4 groups x 250, NUTS (5) | 1315.79 | -1.37 | 0.83 | 0.59 |
  | SMC 4 groups x 250, NUTS, target_ess 0.9 (5) | 1316.09 | -1.07 | 0.50 | 0.32 |

  Times per fit on this Mac (CPU): NSS ~20 s; SMC 1000 HMC 23 s, NUTS 95 s,
  NUTS with target_ess 0.9 240 s.

  - On a correlated Gaussian in a uniform box (known lnZ = 0) SMC is right:
    -0.05 with sd 0.07, stated 0.10. The transit's difficulty is its shape.
  - Both nested samplers are biased low here (the guide's warning about wide
    jitter priors); the dynesty test passes because both err the same way.
  - SMC's Z estimate is unbiased but right-skewed: noisy runs come out low in
    log. Fewer particles per group (the groups) and fewer temperatures make it
    worse; NUTS moves and target_ess 0.9 make it better. The usual error formula
    from the weights was 8x too small (0.10 vs 0.82); the groups' spread is
    closer (0.59 vs 0.83).

- Error estimate: the particles form `ngroups` independent runs (vmapped, each
  with its own temperatures and tuning); lnZ = log of the mean of their Z,
  lnZerr = sd of their lnZ / sqrt(ngroups); the posterior draws come from all
  groups, each weighted by its Z.
- **Defaults, decided by the user:** 4 groups of 1000 particles (4000), with
  NUTS moves and target_ess 0.9 (the setting that was unbiased for single runs
  of 1000). Not yet verified over several seeds as a whole (about 16 min per
  fit of this 200-point transit on the CPU); the user will ask for the exact
  checks of the reference later: IS on the Gaussian with known lnZ, and a
  direct grid integral of the transit's evidence.
- Default sampler of `dataset.fit` and `fit_many` stays `blackjax-nuts`.
- Tests `tests/test_smc.py`: Gaussian evidence and posterior (NUTS and HMC
  moves), options, a fit through the front end (files, reload, summary,
  `lnZ_smc`), (slow) against NSS on the transit with cheaper settings, (slow)
  checkpoint resume with the same draws.

### 3.12 Physical phase curves: Lambertian, kelp, Hu et al. (2015) (2026-12-16)

The user asked for the Lambertian phase curve (Deline et al. 2022, as juliet),
Hu et al. (2015)'s semi-analytical model and kelp's phase curves (ported: kelp
does not run with current JAX). Decisions, agreed with the user from a plan:

1. Hu et al. in full: the asymmetric reflection with free band boundaries
   (`hu_reflection`), and the thermal photosphere of Cowan & Agol (2011) with
   optional cloud boundaries tied to the temperature map (`hu`).
2. kelp's inhomogeneous model is normalised by its maximum over a fixed dense
   phase grid (kelp: over the data's phases).
3. Thermal integrals by Gauss-Legendre quadrature over the visible hemisphere,
   validated against kelp at high resolution.
4. As juliet: the Lambertian uses the true anomaly and inclination, the kelp
   and Hu models the circular phase angle; a warning for kelp or Hu with a
   free or non-zero eccentricity.
5. The stellar temperature is a prior, `teff`.
6. No `nknots` interpolation option.

Code:

- `osiris/models/phasecurves.py` (new): the functions. kelp's code is BSD-3
  (Brett M. Morris), its licence in `licenses/KELP_LICENSE.rst`; the module
  header credits it.
  - `lambertian`, `lambert_phase_function` (atan2 form, smooth at full phase).
  - `homogeneous_reflection` (Heng, Morris & Kitzmann 2021): kelp's Sobolev
    terms rewritten as `Psi_S = 1 + sin^2 x R`, `Psi_C = -1 + 5/3 cos^2 x -
    sin^4 x R`, `R = log tan(x/2) / cos x`, `x = |alpha|/2`; towards the transit
    `R = -2 atanh(tan(e/2)) / sin e`, `e = (pi - |alpha|)/2`, which has no
    cancellation (kelp's `Psi_0` loses 3e-7 of the value within 0.01 rad of the
    transit).
  - `inhomogeneous_reflection`: kelp's six branches, with the second made strict
    (`alpha + h < h`; kelp counts alpha = 0 in two branches, a jump of 0.058 of
    the unnormalised flux there), phi sanitised per branch for finite
    gradients, the flux extrapolated as `d^2` within 0.01 rad of the transit
    (kelp's 1/cos(alpha/2) cancellation), normalised by the maximum over 1440
    phases refined by a parabola (the band's kinks limit that to ~1e-6
    relative). Invalid (zero likelihood): no `g` for `A_g` (e.g. `A_g < 0.05`
    for w0 = 0.3, wp = 0.5), `x1 > x2`, `w0 + wp > 1`.
  - `band_planck_table`/`band_planck`: the band-integrated Planck function on a
    log-T grid (1 K to 1e5 K, 4096 points, logsumexp), cubic Hermite in ln T;
    5e-11 from direct integration; built once per instrument at model setup
    (enters the batch key).
  - `kelp_thermal_grid`: kelp's Hermite temperature map on 512 phases, 32 x 20
    Gauss-Legendre nodes (observer longitude with weight cos u, latitude with
    cos^2), then `periodic_interp` (Hermite with FFT derivatives; 1e-9 for
    curves like these). Against kelp's own grid: 1.2e-3 of the peak at juliet's
    75 x 5, 4e-5 at 400 x 40, 1.6e-6 at 1600 x 100; doubling our nodes changes
    < 1e-7. About 1 ms per value + gradient.
  - Hu et al.: `hu_profile(eps)` (the periodic solution of dP/dxi =
    (max(cos xi, 0) - P^4)/eps) interpolated from a table over log10 eps in
    [-3, 4] (281 rows x 1024 longitudes; [-5, 4] since 3.14; implicit trapezoid + Newton on the
    periodicity, built once in 0.9 s under `ensure_compile_time_eval`), with
    the limits blended in (< 1e-3: max(cos, 0)^1/4, > 1e4: pi^-1/4) and the
    mirror for eps < 0. Within 5e-6 of scipy Radau. `hu_reflection_phase` (Eq.
    A.1-A.8, closed form), `hu_phase_integral` (q' by Gauss-Legendre between
    kinks; 3/2 for an empty band), `hu_boundaries` (the dayside crossings of
    `T0 P(xi) = tcond`), `hu_thermal_grid` (its integral redone in 3.14).
    The clouds are `hu_cloud_intervals` (up to two cold dayside strips, with
    `hu_cloud_reflection` and `hu_cloud_phase_integral` linear in the region):
    the dayside is coldest 2-18 degrees downwind of the morning terminator, so a
    `tcond` between the temperatures there and at the terminator leaves a clear
    strip at the terminator and a cloud strip inside. The single band used
    before took the clear strip for the whole western side: the model jumped
    there (25.8 in ln L for Kepler-7b at eps = 55, tcfrac = 0.0417).
    `hu_boundaries` is now the clear band around the hottest point.
  - Hu et al. equations used: Eq. 3 (reflection), 4-7 (thermal), 10-11 and
    A.9-A.10 (`r0 = A_B / (1 + 2/3 kappa q')`, `r1 = kappa r0`, so the Bond
    albedo stays the parameter). The cloud boundaries use `T0 P(xi)` without the
    greenhouse factor `f`: confirmed against the paper (2026-12-24), Sect. 3.3 defines
    them by `T0 P(eps, xi) = Tc`; its discussion gives `Tc` to `f Tc` as the realistic
    range of the true condensation temperature. Draws with `r0 + r1 > 1` are rejected.
- `priors.py`: `PHASE_CURVE_MODELS` (key prior and parameters of each model),
  `THERMAL_MODELS`; the names reserved; `model_report` and
  `check_phase_curves` know the models.
- `models/model.py`: the components per planet and dataset (`pp['pc']`), summed
  with the sinusoidal and Cowan & Agol terms and multiplied by the visible
  fraction: `transit x (1 + F x vis)` (juliet: the same, `vis = (eclipse -
  1)/fp` with a 100 ppm placeholder `fp`). `fp_` is needed only with a
  sinusoidal or Cowan & Agol term, otherwise refused as unused.
  `planet_phase_curve`, `phase_curve_parameters` (albedos, q, ...).
  **Bug fixed on the way:** `applies('fp')` matched `fprime` as a prefix (an
  `fprime` prior switched on an eclipse); prior names are now matched on their
  first word (also in the corner plot).
- `load(filters={inst: (wavelength_m, transmission)})`: checked (metres: an
  error for microns), in the fingerprint and `inputs.npz`, back with
  `fit.load`. juliet's `kelp_filt_wav`, `stellar_teff`, `kelp_ntheta`, ...
  options of `fit` raise a `TypeError` naming the replacement.
- `fit.phase_curve_samples`, summary rows `fday/fnight/fmax/fmin/pcamp_
  {tag}_{inst}_ppm`, `pcoffset/pcoffmin_..._deg` and each model's quantities;
  `utils.curve_quantities` (shared with the Cowan & Agol rows, which now use
  1440 phases and parabola-refined extrema).

Signs (checked numerically): alpha < 0 before the eclipse, when the eastern
hemisphere faces the observer; `pcoffset` > 0 = maximum before the eclipse.
Hu's eps > 0 puts the hot spot east (+20 deg at eps = 1) and the maximum
before the eclipse; a dark band at xi > 0 moves the maximum after it. kelp, as
juliet calls it (`xi = 2 pi (phase - 1/2)`, phase from the transit), has the
opposite sign: `hotspotoff = +25` gives the maximum ~23 deg *after* the eclipse,
and a bright band at x > 0 brightens the curve after it. kelp's docs state no
direction. Kept as juliet for compatibility; documented in the guide.

Found in juliet and kelp (not changed there):

- juliet's Lambertian takes the true anomaly from batman's `m[1]`, which with
  supersampling has the supersampled length (n x factor), so the model fails
  to broadcast; osiris evaluates all phase curves at the central times.
- juliet's own kelp test passes the filter wavelength in microns (kelp wants
  metres).
- kelp: float32 constants; `reflected_phase_curve` is NaN at alpha = 0 and
  +-pi; the inhomogeneous model sorts phases with NumPy (not traceable),
  normalises over the given phases (NaN at full phase poisons the maximum)
  and double-counts alpha = 0.

Tests (`tests/test_phasecurves.py`; kelp's code in `tests/_kelp_ref.py`, a copy
of `kelp/jax/jax.py` at 0b17e73 with float64 constants):

- homogeneous reflection vs kelp: 1e-9 relative away from the transit, 1e-8 of
  the peak everywhere; A_g to 1e-14; finite gradients at 0 and pi.
- inhomogeneous (before normalisation) vs kelp: 1e-12 away from the transit,
  1e-8 of the peak everywhere; normalised vs kelp's maximum over 200000 phases:
  1e-5; smooth at alpha = 0, d^2 at the transit, finite gradients.
- band Planck, periodic interpolation, kelp thermal vs kelp's grid (75 x 5
  between 3e-4 and 3e-3; 900 x 90 within 1e-5) and node convergence; Hu
  profile vs scipy (eps in 1e-3 ... 5e3, both signs), reflection vs quadrature
  (3e-16), q' = 3/2, boundaries, gradients; Lambert sphere vs a disk
  integral.
- every model through `load`: the light curve out of transit and eclipse is
  `1 + F` (the functions at the circular phase angle), 1 in totality, finite
  gradients also at the exact centres.
- prior rules (missing names, `teff`, `filters`, `fp` unused, no limb
  darkening, x1prime, the fprime regression, the eccentric warning), the
  fingerprint and batch key of filters, a short fit with the summary rows and
  `fit.load`.
- reference (juliet 2.2.10, `jax` branch, with `_kelp_ref` patched in): the
  Lambertian (eccentric orbit; per instrument, with a sinusoidal term), kelp
  homogeneous reflection (alone, with Cowan & Agol, with light-travel delay):
  the light curves agree to 2.4e-8.
- slow: fits recover simulated Lambertian, kelp reflection, kelp thermal and Hu
  phase curves.
- (Asked by the user after the first version.) `hu` together with another
  physical model for the same planet and instrument (`hu_reflection`,
  Lambertian, kelp reflection or kelp thermal) is refused at `load`: Hu et
  al.'s model already has its reflection (with the cloud band derived from
  `tcond`, `kappa`) and its thermal emission. Different instruments may have
  different models. Test `test_hu_is_not_combined_with_other_physical_models`.
- `examples/09_physical_phase_curves.py` (7 min on the M-series CPU): an
  optical (0.4-1.1 micron) phase curve made with Lambertian A_g = 0.25 + kelp
  thermal (C11 = 0.2, hotspotoff = 25, f' = 0.75; T_eff 6800 K, a = 3.2),
  60 ppm per 2 min, 1.2 orbits. Fit with that model: A_g 0.23 +- 0.05,
  hotspotoff 23.9 +- 2.7, C11 0.208 +- 0.012. With f' free as well, A_g, f'
  and the offset mixed slowly (ESS ~ 26 for 2 x 500 draws, 12 min): A_g and
  the dayside temperature are nearly degenerate in one optical band, so the
  example fixes f'. Hu et al. on the same data: epsilon = -2.2 +- 0.14
  (westward, as kelp's positive offset), A_B 0.71, BIC 9.7 worse than the
  true model. The gradient of a kelp thermal model costs ~4.6 ms (1150
  points; the 512 x 32 x 20 band-Planck evaluations dominate, independent of
  the number of points).

### 3.13 Read the Docs documentation (2026-12-16)

The user asked for documentation to publish on Read the Docs, with a user guide and
tutorials.

- Sphinx + MyST-NB + furo in `docs/` (`docs/conf.py`, `.readthedocs.yaml`, extra
  `docs` in `pyproject.toml`). `notes.md` and `osiris_plan.md` are excluded from the
  site.
- `docs/guide/` moved to `docs/user_guide/` (`README.md` -> `index.md`; `juliet.md` to
  `docs/`). New pages: `data_and_priors`, `model` (how the model and likelihood are
  built), `results`, `parameters` (every name), `troubleshooting`; top level `install`,
  `quickstart`, `development`. `01_transits` now holds only the transit-specific parts.
- `docs/api.md` and `docs/make_api.py` removed: the API pages (`docs/api/*.rst`) are
  generated by autodoc at build time (napoleon, numpydoc).
- Tutorials: ten notebooks in `docs/tutorials/`, from the examples plus a new one on
  `fit_many` (a transmission spectrum). Stored with their outputs
  (`nb_execution_mode = 'off'`); fits in `docs/tutorials/fits/` (git-ignored). Short
  chains where they converge; defaults (or 2000 draws) where `report()` warned: the
  joint fit (b, p, rho) and the GP transit (b, a). Tutorials 5 and 6 keep short runs
  and say so in the text.
- Docstring fix: the `Returns` block of `Plots.phase_folded_lc` (a literal across a line
  break broke the reST).
- Build: no warnings by default; with `-n`, only references to undocumented helpers.
- (Asked after the first version.) Figures at twice the resolution (inline backend
  `retina`, set in each notebook's hidden setup cell; the pages keep the display size
  from the image metadata), and the tutorials' own figures in the plotting tool's style:
  `osiris.style.use_style()` and the fit-plot colours, now public in `osiris.style` as
  `DATA`, `MODEL`, `BAND` (`plots.py` takes them from there; values unchanged).
  Notebooks: 4.5 MB in all.
- (Asked next.) `full_model_lc` plots times relative to the floor of the first BJD
  (`Time [BJD_TDB - N]`), as `plot_rv`, `full_model_rv` and `plot_gp` already did (the
  axis showed 2.46001300 ... with a 1e6 multiplier). `tests/test_plots.py`: 8 passed.
- `import osiris` imports `tqdm.auto` with its "IProgress not found" TqdmWarning
  silenced: numpyro and blackjax import it for their progress bars, and in Jupyter
  without ipywidgets it warned at the first fit (even with `progress=False`) before
  falling back to text bars, which work. Checked in a kernel without ipywidgets: no
  warning, numpyro's text bars shown; `import tqdm.auto` alone still warns there.
- (Asked next: no progress bars while fitting.) The tutorials passed `progress=False`,
  and without blackjax's optional `jaxtap`, `blackjax-nuts` printed only one line per
  stage. Now `blackjax[progress]` (jax-tap, tqdm) is a core dependency and the
  `progress` extra is gone. `samplers/nuts.py` draws its own bar (`_Bar`, fed by
  `jaxtap.record` on the outermost scan; a thread redraws it): one bar for the whole
  warmup and one for all the draws. blackjax's own `progress_bar` resets at each scan,
  so with checkpoints (draws in 10 chunks) it showed ten 100-step bars and no overall
  time left; with `chain_method='sequential'` it restarted for each chain. The caller
  sets the bar's `offset` before each compiled call, and the sequential paths now wait
  for each chain (`block_until_ready`) so the offset matches. Without jaxtap, or if
  the bar cannot start, it prints one line per stage as before; chunked draws without a
  bar (numpyro-nuts with checkpoints) print a line after each chunk. Cost on tutorial
  1's fit: 33.3 s without bars against 33.9 s with them. Same draws with and without.
  The Ctrl-C test now interrupts in `_sample_chunks`, which calls `_stage` only once.
  Tutorial 01 shows the bars; the notebooks keep only the final state of each `\r`
  line (as a terminal shows it).
- `docs/_static/custom.css`: wide notebook tables (astropy `summary()`, `noise()`)
  scroll sideways with a scroll bar, compact and striped; text outputs scroll too.

### 3.14 Phase grid of the thermal models; Hu et al. thermal integral (2026-12-17)

The user asked whether osiris has juliet's kelp interpolation knots. It does not: the
kelp and Hu thermal models are computed on `PHASE_GRID` (512 phases over the orbit) and
interpolated to the data (`periodic_interp`); the reflection models (kelp homogeneous,
inhomogeneous, Hu reflection) are computed at every data phase. `juliet.md` said "the
model is evaluated on a fixed phase grid" for all of them: corrected.

- Grid vs direct evaluation, kelp thermal: <= 3e-10 of the peak in the optical, 2e-7
  at 4.5 um (150 random parameter sets per band: offset +-80 deg, omega_drag 0.1-50,
  alpha 0.05-2, c11 0-0.6, teff 3500-10000 K).
- The same check on the Hu thermal model found a bug in the integral itself, not the
  grid: 32 fixed longitude nodes are not enough where the profile has a terminator
  edge (`P -> max(cos xi, 0)^1/4` at small eps: distance^1/4, plus boundary layers
  next to it), which moves across the nodes with the phase. Against an accurate
  reference: up to 8e-3 of the peak at 4.5 um and 1e-2 at 15 um for eps <~ 0.01 (80
  and 156 ppm on a 1% peak), 1e-3 at eps = 0.03; optical < 7e-4.
- Fix (`hu_thermal`, `hu_thermal_grid` now calls it on `PHASE_GRID`): the longitude
  integral is split at the visible terminator `c = (alpha mod pi) - pi/2`, with
  `u = c -+ L t^2` on each side (32 Gauss-Legendre nodes per side; t^2 beat t, t^3,
  t^4 over the eps range: t^4 lost at eps 0.1-1), and 12 latitude nodes (4e-7; 20
  gave 2e-8). `_profile_at` interpolates `P^4` (cubic Hermite, one-sided derivatives
  at the terminator nodes, which are grid nodes) instead of `P`: at eps = 0 the
  interpolated `P` was off by 2e-4 of the peak at 15 um. Now, against scipy's
  profile and quadrature: <= 4e-5 of the peak for |eps| >= 3e-3 (both signs, optical
  to 15 um; 1e-5 in the optical) and 5e-7 at eps = 0; grid vs direct < 1e-6. Cost: 3.2 ms per value
  + gradient (2000 phases), was 1.8 ms.
- Below |eps| = 1e-3 `hu_profile` blended linearly between the eps = 1e-3 row of the
  table and `max(cos, 0)^1/4`, which is not the solution there: the dusk-terminator
  value goes as eps^1/7, the nightside as eps^1/3, the layers' width as eps^4/7, so the
  gas past the dusk terminator was too cold (P off by 0.18 at eps = 1e-4; nightside 4.7x
  too cold). Flux too low before the eclipse: up to 5e-3 of the peak at 15 um around
  eps = 3e-4 (54 ppm on a 1.2% peak), 3e-4 at 4.5 um, < 2e-6 in the optical.
  (Asked next: fixed.) The table now starts at 1e-5 (`_HU_LOGEPS` -5 to 4, 361 rows;
  built in 1.1 s, was 0.9 s); the linear blend is kept below 1e-5 (within 4e-5 of the
  peak at 15 um there; a blend in eps^1/3 was no better). Rows below 1e-3 are within
  4e-5 of scipy in P (second order in the step: 64 steps per longitude give 1e-5, 128
  give 2e-6, at 2 and 4 s, with the same flux), at the terminators. Flux for 1e-5 <=
  |eps| < 1e-3: <= 2e-4 of the peak at 15 um, 4e-5 at 4.5 um, from the 1024-longitude
  grid of the profile, which does not resolve the thinnest layers (0.35 deg at eps =
  1e-4).
- Test: `test_hu_thermal_against_quadrature` (4-5 um and 0.6-1 um; eps 0, 0.01,
  0.3, -1; 7 phases): the fit's model against scipy `quad` split at the terminator
  of scipy's profile (< 1e-5 of the peak; the new code 1.7e-6, the old 1.8e-3), and
  grid vs `hu_thermal` at the phases (< 1e-6); 13-17 um at eps 3e-4 and -3e-5 (< 3e-4
  of the peak: 3e-5 and 1.6e-4; the old blend 4.5e-3 and 4.1e-4).
  `test_hu_profile_against_scipy` also at eps 1e-5, 4.4e-5, 2.2e-4 (5e-5 in P).
  `_hu_reference` now uses `_hu_reference_profile` (a callable, mirror for eps < 0,
  exact at eps = 0).

### 3.15 Asymmetric (catwoman) transits (2026-12-17)

The user asked for catwoman's asymmetric transits (Jones & Espinoza 2020; Espinoza & Jones
2021), from a plan. Decisions, from the user:

1. Asymmetric transits also with eclipses and phase curves; the eclipse need not be
   asymmetric. Taken here: the eclipse and phase curves use the circle of the same area,
   `sqrt((p1^2 + p2^2)/2)` (juliet has no catwoman eclipses).
2. `phi` per planet only (as juliet).
3. Summary rows: the area-equivalent depth, `p1 - p2` and Espinoza & Jones's depth
   difference (below).
4. `MissingPriorError` suggests `phi_p<n>` fixed at 90.

**catwoman, as read and measured (1.1.0, `c_src/common.h`, `_rsky.c`).** The planet is two
half-disks of radii `rp`, `rp2` on either side of a line through its centre at `phi +
psi`, `psi = atan(-cos i / tan(w + f))`; the flux is batman's annulus integration with an
11-case semicircle-circle overlap area. At `phi = 90`, `rp` is the trailing limb (the
larger `rp`, the later the last contact); Espinoza & Jones (footnote 1): leading =
morning, trailing = evening. `(rp, rp2, phi)` equals `(rp2, rp, phi -+ 180)`. With
`fac=5e-4` catwoman matches batman to 0.007 ppm for equal radii; with its default
`max_err = 1` ppm, 1 ppm. juliet (2.2.10) computes `fac` once at its initial radii (0.1,
0.1), so its catwoman models are good to about 1 ppm.

**catwoman edge case found:** for b > 0 and `phi != 90` it is off by ~500-760 ppm within
|X| < 7e-8 R* of the conjunction (|t - t0| < 4e-9 d here), i.e. at a data point exactly at
`t0`. A brute-force pixel area (uniform star) agrees with osiris there and with both
elsewhere. Not reported upstream yet (a question for the user). The reference tests keep
their times off `t0`.

**Model** (`planet.catwoman_flux`, `orbit.catwoman_position`). For each circle of radius
`r` about the star's centre, the covered angle is the overlap of the arc inside each
planet disk (half-width `arccos((r^2 + d^2 - R^2)/(2 r d))`) with the arc inside its
half-plane (half-width `arccos(s/r)`, `s` the signed distance of the line), in closed form
(wrapped intervals); `deficit = int I(r) r angle(r) dr / int I dA`. The integral is split
at the radii where the angle changes form (|d - R|, d + R for both radii, |s|, the four
ends of the diameter), restricted to [max(0, d - pmax), min(1, d + pmax)], each piece with
16 Gauss-Legendre nodes clustered at its ends. Every batman law through `intensity`.

- Convergence (128 nodes as reference, 7 laws x 5 geometries): 8 nodes 0.3 ppm, 12 nodes
  0.03, 16 nodes 0.008 (exponential law 0.1: singular at the limb). With [0, 1] as the
  outer breakpoints instead, 12 nodes looked better on two geometries but the support
  intervals were wasted; the restricted split is used.
- Against catwoman (`fac=5e-4`), 6 laws x 6 geometries (phi -90 ... 90, b 0 ... 0.9,
  e = 0.3, w = 40 and 200): < 0.1 ppm (0.05 for power-2 at 24 nodes: catwoman's step); exponential only
  with the planet on the disk (catwoman stops that integral short of the limb, as batman).
- Equal radii against `transit_flux`: 0.006 ppm (quadratic), < 0.02 ppm every law.
- Uniform star against a scipy chord integral of the area (40 random configurations):
  < 1e-8.
- Cost: 5.3 ms for value + gradient of 2000 points (CPU), against 0.4 ms for the
  quadratic `transit_flux` and 0.7 ms for power-2 (16 nodes; 12 nodes 4.7 ms, 8 nodes
  3.2 ms). Gradients finite at a centred planet, contacts, `phi = +-90`.

**Front end.** `p1_p<n>[_inst]`, `p2_p<n>` with the suffix of `p1` (juliet), `phi_p<n>`
(suggested fixed 90), `b_p<n>`. Problems listed in `MissingPriorError`: `p_` and `p1_` for
one planet and dataset, `r1`/`r2` with `p1`/`p2` (juliet has none either), a planet map
with catwoman radii, an unused `phi_`, a fixed `phi` beyond +-90 or a uniform prior
reaching beyond. Draws with `|phi| > 90`, a negative radius, or `b > 1 + min(p1, p2)`
(juliet's rule) are rejected. `geometry` gives `p` (same-area radius), `p1`, `p2`, `phi`;
`phi` is a reserved word. Batching: the `catwoman` flag is part of `config`, so of the
structure key.

**Summary rows** (`fit._catwoman_rows`, per `p1`/`p2` suffix, when either is fitted):
`depth1_ = p1^2/2`, `depth2_ = p2^2/2` (ppm; Espinoza & Jones Sec. IV.1, the depth of each
limb), `depth_ = depth1 + depth2` (the total, area-equivalent depth), `ddepth_ = depth2 -
depth1` (their Delta delta = delta_2 - delta_1: morning minus evening for phi = 90), and
`dp_ = p1 - p2`. The limb depths themselves were not asked for; added because the paper
recommends reporting them (with the total).

**Tests** (`tests/test_catwoman.py`, 22 tests, 45 s): equal radii for every law, the
uniform-star area, the swap symmetry, the trailing limb at phi = 90, no transit behind the
star, gradients (finite differences 1e-5), catwoman for every law (reference), the prior
rules and errors, the model through `load` (two instruments, a shared `p1_p1_A_B`,
supersampling) against the flux function to 1e-12, juliet's rejections, the eclipse and
Cowan & Agol phase curve identical to the same-area circle outside the transits, juliet's
catwoman models (reference: 30 prior draws, two instruments, one supersampled; model <
1e-5 against juliet, < 1e-7 against catwoman with a fine step at juliet's parameters, lnL
within the model-difference bound), and a short fit (recovery, the summary rows, reload,
`orbit`, `evaluate`, plots). `catwoman>=1.1.0` added to the `test` extra and installed in
the `osiris` env (it was only in the base Anaconda).

**Example** (`examples/10_asymmetric_transit.py`, 3.5 min): a JWST-like white light (30 s,
200 ppm) of a planet with p1 = 0.150 (evening), p2 = 0.135 (Delta delta = -2137 ppm).
With `t0` normal(truth, 0.001 d) the asymmetry went into `t0` (+48 +- 20 s) and Delta
delta came out -60 +- 920 ppm (limb depths correlated -0.99): Espinoza & Jones's
degeneracy between the time of transit and the limbs, not a model error. With `t0` known
to 5 s: p1 0.1497 +- 0.0008, p2 0.1351 +- 0.0009, Delta delta -2086 +- 228 ppm, correlation -0.83. The BIC
then prefers the circle (by 9.4: at its maximum likelihood the circle still moves `t0`,
the BIC ignores the prior), the importance-sampling lnZ the semicircles (by 37.7). The
guide says to fix or constrain `t0` and to compare by lnZ.

**Tutorial** `docs/tutorials/11_asymmetric_transits.ipynb` (asked next; 13 min, mostly the
4 x 1000 fit with `target_accept=0.95`, which still had 1 divergence at b = 0.24 in 4000
draws, R-hat 1.005, ESS > 900; with 2 x 1000 and the default 0.9: 2 divergences, ESS 369
for b). The model (a drawing of the semicircles), Espinoza & Jones's limb depths and their
definitions, the difference from the same-area circle (up to 800 ppm, brighter at ingress,
fainter at egress, nearly antisymmetric), the fit (Delta delta -2102 +- 232 ppm against
-2137), the correlated limb depths (-0.83), the t0 degeneracy (with t0 to 86 s: -60 +- 937
ppm, t0 +48 s), circle against semicircles (lnZ +37.8 for the semicircles, BIC -9.4), and
how to combine with phase curves.

### 3.16 Forward models (2026-12-17)

The user asked for forward models: `osiris.load` with the priors, every parameter fixed,
and `dataset.generate_forward_model(...)` giving the model a fit would use, with the
instrumental models (linear, GP) of the regressors given to `load`. Decisions, from the
user: (1) a GP adds a random draw with the fixed hyperparameters; (2) `noise=True` adds
Gaussian noise from `yerr_lc`/`yerr_rv` and `sigma_w` (simulated data); (3) fixed priors
only, anything else raises; (4) the times go to `load`.

- **Forward-model dataset** (`load.forward`): `t_lc` and/or `t_rv` without `y_lc` / `y_rv`.
  Errors optional (0 if not given; `load.errors_given`). Placeholder fluxes 1 and RVs 0, so
  every later step (groups, regressors, sorting by a 1D GP regressor, supersampling, maps,
  filters, `MissingPriorError`) is the one of a fit. Differences: every prior must be fixed
  (non-fixed ones listed, in the user's names); non-finite points raise instead of being
  dropped (the output has one value per time given); `out_folder`, `save()` and `fit()`
  (also through `fit_many`, in `fit._prepare`) are refused; missing-prior suggestions are
  fixed values (`forward.fixed_suggestions`: jitters 0, otherwise the centre of the usual
  suggestion: `mflux`/`theta` 0, `q1`/`q2` 0.5, `t_secondary` t0 + P/2, ...).
- A number is now a fixed prior everywhere (`priors._one`; booleans refused).
- `JaxModel.inputs(inst, t, X, G, N, err)`: the arrays of a dataset or RV instrument at any
  times, built by `_dataset_arrays` (supersampled times, ramp counted from the dataset's
  first time) plus the map windows. The forward model is `components` / `rv_components` on
  these arrays, i.e. the likelihood's own code path. (`evaluate` at new times now uses it
  too: below.)
- `osiris/forward.py`: `generate` (jitted per instrument and option set, model cached per
  options; `ta` defaults to the middle of the RV times given to `load`, as `fit` does).
  GP draw: tinygp `GaussianProcess(kernel, X, diag=1e-10 k(0)).sample(key)` (the jitter makes
  the Cholesky factor exist without white noise; 1e-5 of the GP amplitude). Noise:
  `sqrt(variance)` (`err^2 + sigma_w^2`, ppm for light curves) times a normal draw. Keys:
  `fold_in(PRNGKey(seed), instrument index)`, split into GP and noise. Outputs are put back
  in the order of the times given (GP sorting). Parameters a fit would reject (`valid`
  False) raise. New times: `times`, `linear_regressors` (standardised with `lm_stats`),
  `GP_regressors`, `non_linear_regressors`, `yerr` (required with `noise=True` where `load`
  had errors), all keyed by instrument (groups work).
- `examples/simulate.model_light_curve` now uses it (identical to 4e-16 on example 9's
  truth).
- Tests (`tests/test_forward.py`, 9 quick in 11 s + 1 slow in 17 s): light curves (two
  planets, group, shared p, standardised linear model, ramp, multiplicative function,
  supersampling, dilution) and RVs (two planets, `secosomega`, quadratic trend, linear model,
  additive function of an activity regressor) equal `components` / `rv_components` of an
  ordinary dataset with the same priors (1e-15 / 1e-12), and the composition by hand; new
  times (reversed subset) equal the load times; supersampled model on a fine grid; eclipse +
  Cowan & Agol with the `t_secondary` suggestion and light-travel delay; a pixel eclipse map
  at new times; GP draws seeded, in the order given (unsorted regressor), covariance of 3000
  draws = the Matern kernel; george kernel amplitude in ppm; noise sd = sqrt(yerr^2 +
  sigma_w^2) to 2%; every error. Slow: simulate with noise, fit with NUTS, the truth within 4
  sigma.
- Docs: `docs/user_guide/forward_models.md`, the API page, README, the priors page (numbers).

**`evaluate` at new times through `JaxModel.inputs`** (asked next, after comparing the two
ways). `LCModel._at_times` and `RVModel.evaluate` assembled the model by hand (planets,
dilution, linear model, ramp, function: a copy of the order in `components`); now they
call `components` / `rv_components` on the arrays of `JaxModel.inputs`, so a change to the
model reaches `evaluate(t=...)` too. The GP is unchanged (conditioned on the data's
residuals, predicted at the new inputs; these need not be sorted, so `inputs` may leave
`G` out). The regressor checks at new times are one function,
`evaluate.regressors_at`, shared with the forward model; `results.lc` keeps ignoring
regressors an instrument does not use (`strict=False`), `results.rv` and the forward model
refuse them, as before.

- **Bug found and fixed:** the compiled function of `evaluate(t=...)` closed over the new
  times, and its cache key held only their number, so a second call with other times of
  the same length returned the model at the first times (light curves and RVs; e.g.
  `evaluate(t=t1)` then `evaluate(t=t2)`; plots were not affected: each instrument's
  grid is evaluated once). The arrays are now an argument of the compiled function
  (`_run_dict(..., extra=)`). Test `test_evaluate_new_times_of_the_same_length`.
- Eclipse maps at new times now use the fit's eclipse windows (the old path computed the
  occultation at every time). Identical for draws a fit accepts; for `parameter_values`
  whose eclipse leaves the windows (`valid` False), those draws are recomputed without
  windows (`test_evaluate_map_outside_the_fit_windows`: exact; the windows alone would be
  off by > 1e-4).
- `test_evaluate_at_new_times_is_the_fit_model`: `evaluate(t=...)` (model, every component,
  `evaluate_transit`, supersampling) equals the forward model and `components` on `inputs`
  to 1e-15.

### 3.17 Where the divergences are (2026-12-18)

Prompted by a real fit (WASP-18 b, TESS sector 96, occultation only, SHO GP, `target_accept`
0.95): 13 divergences, all at the ends of `sigma_w` (log-uniform 0.1 to 1000 ppm, errors 540
ppm). A jitter far below the errors is unconstrained: its posterior is flat in log down to the
prior's floor and falls steeply above ~30 ppm (the likelihood changes as `sigma_w^2 =
exp(2 log sigma_w)`), which a step size tuned to the bulk overshoots. The divergences followed
the step size (chains at 0.32, 0.22, 0.18, 0.12: 10, 1, 2, 0 divergences); `fp` agreed between
chains to 1 ppm (sd 25), correlation with `log sigma_w` -0.02. A transit + eclipse fit of
another sector had the same jitter posterior and no divergences: its step size was 0.04-0.06.

The report's warning said "raise target_accept (e.g. 0.95)" when 0.95 was used. Now
`JaxResults.divergence_edges()` returns the free parameters whose divergent draws lie outside
the central 80% of their posterior more often than chance (binomial with probability 0.2,
below 0.01 / number of parameters; at least 3 divergences), and the warning gives the counts
per chain, those parameters (with the jitter advice for `sigma_w`), and a `target_accept`
above the one used (0.95, then 0.99; at 0.99, reparametrise). On the WASP-18 fit it names
`sigma_w_TESS96` (11 of 13). Test `test_divergence_warning_names_parameters_and_the_target_accept_used`.

### 3.18 Draws of the derived quantities (2026-12-21)

`summary()` saved only the median and 68% interval of its derived rows. It now also writes
`derived_samples.npz` (in `OSIRIS_FILES`): one array per derived row, in the summary's
units. The arrays without an index are aligned with `posteriors['posterior_samples']` (the
kept draws of `JaxResults.flat`). Physical phase curves (4000 draws) and maps (2000) use a
subset of the draws: the file then stores `index__<name>`, their positions among the
posterior draws, from the new `JaxEvaluator.draw_index` (the same seeded choice as `draws`).
The row helpers return draws instead of rows (`_catwoman_draws`, `_phase_curve_draws`,
`_map_draws`), and `summary` takes the quantiles; the map rows use
`MapPosterior.quantities` (same percentiles as `MapPosterior.summary`). Tests in
`test_fit_recovers_and_reloads`, the phase-curve `test_fit_summary_and_reload` and the emap
fit test: every derived row's median equals the median of its saved draws.

Corner plot (2026-12-22): the derived draws now come from a public
`fit.derived_samples(nsamples=None)` (the dict of `derived_samples.npz`; an int gives the
physical phase curves and maps the same draws and one index). `summary` takes its quantiles
from it, with the same row order as before. `Plots.plot_corner(derived=True)` appends the
derived quantities, labelled with their unit (`depth_p1 [ppm]`); with phase curves or maps
it uses the plots' `N` draws for every panel. Left out: `fp_..._ppm` (the `fp` panels are
in ppm already), and `ecc_`/`omega_` when the plot derives them from
`secosomega`/`sesinomega`. TTV times `T_`, `P_`, `t0_` are offset like the fitted `P_`, `t0_`.
`param_list` takes derived names too. Tests in `test_phase_curve_plots` (every draw) and
the phase-curve `test_fit_summary_and_reload` (a subset of the draws).

### 3.19 kelp thermal: Bond albedo, redistribution, temperature map (2026-12-22)

- `phase_curve_parameters` now reports `kelpth_Ab` and `kelpth_eps` for kelp's thermal
  model (`phasecurves.kelp_albedo_redistribution`): kelp's `Model.albedo_redist`
  (kelp/core.py at 0b17e73) with Gauss-Legendre quadrature (48 nodes in sin(lat), 48 in
  longitude per hemisphere). `A_B = 1 - f'^4 int (1 + h_11)^4 dOmega / pi`, independent
  of `T_eff` and `a`. `epsilon` is area-weighted; kelp averages its grid points, which
  are uniform in colatitude (0.405 there against 0.363 here for the KELP_THERMAL
  parameters). Negative temperatures count as 0, as in the phase curve. `A_B < 0` is
  possible (with a hot spot `(1 + h)^4` averages to more than 1) and is reported as it is.
- `kelp_h11` and `kelp_temperature` are the map that `kelp_thermal_grid` integrates (the
  same function, so the map, `A_B`, `epsilon` and the phase curve cannot disagree);
  `kelp_h11` agrees with kelp's `h_ml` to 1e-8 (kelp's float32 pi). Longitude 0 at the
  substellar point, positive east; kelp's positive `hotspotoff` puts the hot spot west.
- `fit.temperature_map(planet, instrument, nsamples=2000, step=2.)`:
  `maps.TemperatureMapPosterior` (temperatures in K, hot spot refined to 0.05 degree,
  `tmax`, `tmin`, `Ab`, `eps`), cached with the eclipse maps. `Plots.map_posterior`
  falls back to it for a planet without an eclipse map; `plot_map` and
  `plot_map_summary` show it (`instrument=` when several datasets have one; the
  median/s.d. panel uses 2-98 percentile colours, since the s.d. vanishes along lines
  where the parameters do not move the map). `plot_disk`, `plot_hotspot` and
  `plot_lon_profile` raise for it.
- Tests: `test_kelp_albedo_redistribution` (uniform map, kelp's `h_ml`, fine-grid
  integrals, kelp's `albedo_redist` algorithm); `test_fit_summary_and_reload` (the
  derived draws, the temperature map draws, the hot-spot sign against `pcoffset`, the
  map plots).

### 3.20 Extending a finished NUTS run (2026-12-24)

`dataset.fit(..., nsamples=N, extend=True)` continues a finished `blackjax-nuts` or
`numpyro-nuts` run until each chain has `N` draws in total (a total, so that running a script
again adds nothing).

- A finished run leaves `sampler_state.pkl` (`checkpoint.save_state`, from
  `JaxResults.state`): the last state of the chains, step sizes, mass matrices, the Laplace
  whitening, the options, the number of draws and the library versions. `fit_many`'s
  batched fits write it too; `fit_many` itself refuses `extend`.
- `run_sampler(..., extend=state)` skips the search for the maximum and the warmup and
  returns the new draws only; `JaxResults.extended` joins them to the earlier ones
  (`start['extended_from']` lists the earlier lengths, the sampling times add up).
- The draws are those of one longer run, bit for bit on the same device. numpyro's state
  carries its random key; for blackjax the key of draw `i` is now written as
  `fold_in(chain key, i)`, which equals the `split(chain key, n)[i]` used before
  (`jax_threefry_partitionable`, the default in the jax >= 0.12 that osiris needs), so
  the draws of a given seed did not change. A batched fit has other chain keys, so its
  extension is a valid continuation but not the draws of a longer batched run.
- `fit._extension` checks everything before it writes: options that are given must be those
  of the run (except `nsamples`, `progress`, `checkpoint_every`), the state must belong to
  the draws in the folder. The checkpoint of an extension records the draws it continues
  (`extends`); the finished draws stay until the longer run is saved, and
  `posteriors.npz` is now written atomically.
- Tests: `test_fit_extend` (equal to one longer run), `test_fit_extend_refused`,
  `test_fit_extend_resumes_checkpoint`, `test_extend_a_batched_fit`, and the slow
  `test_fit_extend_posterior` (the added draws against an independent run).

### 3.21 Before the first release: folders of finished runs, licences (2026-12-24)

- A folder with a finished run of another sampler now raises a `RuntimeError` (before: it was
  fitted again and the earlier draws replaced). `_prepare` calls `_existing_results` before
  `_write_inputs`: `fit.json` used to be rewritten first, so it recorded options (or, after an
  interrupted run, a sampler) that were not those of the draws. A finished run loaded with
  other sampler options warns which ones had no effect (`checkpoint.ignored_options`), and
  its record keeps the options of the run. `fit.load` takes the sampler from the draws.
  Test: `test_finished_run_and_other_options`.
- Version 0.1.0; Python >= 3.12 (jax >= 0.12 has no release for 3.11).
- `licenses/`: juliet (MIT) and pycheops (GPL-3.0-or-later, `lcbin`) next to kelp.

### 3.22 Speed of `blackjax-nss` on large fits, and the NUTS start (2026-12-31)

**Status: the four changes for NSS are implemented (approved by the user, 2026-12-31) and
checked on a CPU and timed on a GPU; no fit has been run with them yet. The NUTS start is fixed
in 3.23.** Numbers are marked *measured* or *estimated*.

**What happened.** Four fits of LTT 9779 b (the `ltt9779b` project, `nlive=2000`, other options
at their defaults) ran on a V100 (32 GB) for about 21 h. No errors, finite likelihoods, `ln Z`
rising, checkpoints written, but (*measured*, from the checkpoints):

| fit | free parameters | data | steps in ~21 h | per step | steps needed (*estimated*) |
| --- | --- | --- | --- | --- | --- |
| CHEOPS `p4_2` (kelp homogeneous) | 101 | 18388 points, 32 visits, GP each | 23 | 54 min | ~4400 (~165 d) |
| CHEOPS `p4_3` (kelp inhomogeneous) | 104 | the same | 19 | 67 min | ~4400 (~200 d) |
| TESS `p1_4` (thermal + homogeneous) | 27 | 76683 points, no GP | 560 | 2.3 min | ~1330 (~2 d) |
| TESS `p1_5` (thermal + inhomogeneous) | 30 | the same | 110 | 11.8 min | ~1310 (~11 d) |

Steps needed: a step that replaces 200 of 2000 points shrinks ln X by 0.105; the CHEOPS end
point (ln X = -463) is that of an earlier juliet fit of nearly the same model, the TESS one
(information ~130 nats) comes from a Laplace approximation.

**Why, against juliet.** An earlier juliet fit of `p4_2`'s model (dynamic dynesty, `rwalk`,
1000 live points, 14 cores) used 52.9 million likelihoods, ~4.5 h (*estimated* from 4.3 ms per
likelihood):

| | juliet rwalk | osiris NSS, V100 | factor |
| --- | --- | --- | --- |
| likelihoods per new point | 116 | ~2475 (505 slice moves x 4.9) | 21 |
| new points | 457000 | ~880000 | 2 |
| lockstep waiting | - | x2.5 | 2.5 |
| likelihoods per second | ~3300 | ~385 | 8 |

- *Slice moves*: default `5 x ndim`. dynesty's `rwalk` makes `ndim + 20` proposals of one
  likelihood each (its budget is shorter, it is not more efficient: about half are rejected and
  the steps are small); its `rslice` makes `ndim + 3` moves.
- *Lockstep*: the chains are vmapped, so every slice move waits for the slowest chain (6262
  batches per step where a chain needs 2475).
- *GP*: tinygp's quasiseparable solver is a recursion over the points (two `lax.scan` per
  visit), and the visits follow one another: 36776 sequential iterations per likelihood. A GPU
  spends ~14 us on each whatever the batch: ~0.5 s per batch of 200, against 0.15-0.18 s on
  the CPU of this Mac.
- *Inhomogeneous reflection*: `_inhomogeneous_sobolev` evaluates 18 antiderivatives per point
  (six geometric cases) of which at most 4 are used.
- *Diagnostics*: the dead points keep blackjax's `update_info` (3.3 MB per step for `p4_2`, ~15
  GB over a run), on the GPU and in every checkpoint. It is not used.

**Why the tests did not show it.** They check correctness on small problems: 5 parameters and
200 points against dynesty (~20 s), ~15 parameters and 550 points without a GP (223 s). The cost
grows roughly as ndim^2 x points x nlive; scaled to `p4_2` it is over a month on the CPU too
(*estimated*). These notes hold no GPU timing of a fit.

**Changes for NSS (all in osiris, blackjax unchanged).**

1. *GP of all visits together, on GPUs only*: datasets with the same celerite kernel are padded
   to one length (the masks of `fit_many`), stacked and solved in one scan (factorisation and
   solve in the same loop, `unroll=16`): 119 iterations instead of 36776. Prototype *measured*:
   the same likelihood to 5e-13 (relative); on a CPU 3x slower (0.54 against 0.18 s per 200), so
   the CPU keeps the present code. The GPU speed is not measured. Affects all samplers.
2. *Chains that do not wait*: an `update_strategy` for blackjax's NSS kernel (a public hook) in
   which each chain keeps its own place in the slice move, one likelihood per chain and
   iteration. ~2.4x fewer batches (*estimated* from the checkpoints). The random keys can be
   used as now, so the draws should stay the same: that is the test. NSS only, CPU and GPU.
3. *Inhomogeneous reflection with 4 antiderivatives*: the same formula. Prototype *measured*:
   equal to 4e-14 of the peak over 200 random parameter sets; 3.7x faster for that part, 1.5x
   (`p4_3`) and 1.7x (`p1_5`) for the whole likelihood on the CPU. All samplers, CPU and GPU.
4. *Drop `update_info`* from the dead points. Memory and checkpoint size, not speed. Checkpoints
   of runs started before must still resume.

*Implemented* (2026-12-31):

- 1: `models/gp.py` `stacked_log_likelihoods` (used by `_log_likelihood` for light curves and RVs
  when `jax.default_backend()` is not the CPU; `gp.STACK = True/False` forces it). Datasets are
  grouped by kernel and by length (within a factor 8, to limit the padding). The padded points
  come last and carry weight 0, so no huge variance has to be subtracted again. Decreasing
  regressors stay with tinygp. Checked for all nine celerite kernels, with gradients. The arrays
  of the padded datasets take more memory: 0.42 instead of 0.25 GB for 40 likelihoods of `p4_2`.
- 2: `samplers/nss.py` `_update_without_waiting`. The points are identical, bit for bit, to those
  of `blackjax.nss` in three toy problems (60 steps each), with the same number of likelihoods
  per chain.
- 3: `_inhomogeneous_sobolev`. It also removes a double count of the old code at exactly alpha = 0
  with a band ending at exactly x2 = pi/2 (0.230 instead of 0.132; one point, not in the
  normalisation grid, so no effect on fits with sampled longitudes).
- 4: the dead points are kept without `update_info`; older checkpoints still resume.
- Tests: the whole suite was run, slow tests included. All pass (among them `ln Z` against dynesty,
  against NUTS + importance sampling, and SMC against NSS) except nine comparisons with juliet,
  which fail in the same way on the code before these changes (commit ea58298): `test_gp_kernels_against_juliet` and
  `test_rv_linear_and_gp_kernels_against_juliet` (`CeleriteDoubleSHOKernel`, `SEKernel`,
  `ExpSineSquaredSEKernel`), `test_lc_evaluate_against_juliet`, `test_rv_evaluate_against_juliet`,
  `test_rv_gp_and_linear_evaluate_against_juliet`. The environment has juliet 2.2.11 since
  2026-12-27, which corrected errors that osiris had copied from 2.2.10: fixed in 3.23.
- Log-likelihoods of `p4_2`, `p4_3` (GPs forced into one loop) and `p1_5` at prior draws, old
  against new: equal to 2e-15, 2e-15 and 0 (relative).

Then a short GPU test (likelihoods per second at batches of 200, 500 and 1000, old and new code;
a few NSS steps; `cluster/gpu_test.py` of the `ltt9779b` project) before any long run. *Estimated* for `p4_2` with `nlive=1000`,
`num_delete=500` and 5000 likelihoods per second: ~1 day with 2 x ndim slice moves, ~2.5 days
with 5 x ndim.

**GPU test** (job 31182306, V100-SXM2-32GB, 2026-12-31; *measured*). Old and new likelihoods agree
to 2e-15 on the GPU too. Time of one batch of likelihoods, old -> new:

| fit | 200 | 500 | 1000 |
| --- | --- | --- | --- |
| `p4_2` | 445 -> 98 ms | 480 -> 181 ms | 579 -> 333 ms |
| `p4_3` | 522 -> 108 ms | 649 -> 206 ms | 1008 -> 385 ms |
| `p1_5` | 305 -> 88 ms | 1082 -> 352 ms | out of memory (43 GB) |
| `p1_4` | 69 -> 70 ms | 182 -> 182 ms | out of memory (43 GB) |

One sampler step (200 new points, 5 slice moves, the same random numbers and the same number of
likelihoods): `p4_2` 32.7 -> 3.1 s (10.5x), `p1_5` 22.8 -> 3.0 s (7.7x), `p1_4` 5.4 -> 2.3 s (2.3x);
`p4_3` 3.3 s (the old run reached the 20 min limit of the test while compiling). Steps of 500:
`p4_2` 40.6 -> 7.1 s, `p4_3` 6.8 s, `p1_5` 12.7 s, `p1_4` 6.2 s (both out of memory before).

- `_UNROLL` of 4, 16 or 64: 171, 181, 182 ms (`p4_2`, 500): the GP loop no longer sets the time. What
  does is not known (it would need a profile). 2760 likelihoods per second, not the 5000 assumed.
- For the TESS fits batches of 200 are the best: 500 is slower per likelihood for `p1_5`.
- *Estimated* fits (4.94 likelihoods per slice move, +4-6% for the wait at the end of a step):
  `p4_2` with `nlive=1000`, `num_delete=500` 1.5 d with 2 x ndim moves, 3.6 d with 5 x ndim; `p4_3`
  1.7 and 4.2 d; `p1_5` with its present options ~1 d. At `nlive=1000`, `num_delete=500` the
  statistical scatter of `ln Z` alone is ~0.8 for the CHEOPS fits (463 nats of compression).

Not planned: an `rwalk` nested sampler (the user, 2026-12-31). blackjax has random-walk MCMC
kernels (`rmh`, `additive_step_random_walk`, `irmh`) but no nested sampler built on them.

**The evidence itself is the open risk.** Plan 12.4 and 3.6 above: NSS underestimates `ln Z`
with wide log-uniform jitter priors and few slice moves (-0.9 at 5 x ndim for one dataset, fine
at 100 x ndim; in 40-D "needle" toys every nested sampler missed the needle, NUTS + importance
sampling did not). These CHEOPS fits have 32 jitters with LU(0.1, 1e4) ppm. So fewer slice moves
make a fit faster but may bias `ln Z` more: choose the number by a convergence test, repeat with
another seed, and compare with NUTS + importance sampling (Pareto k). Narrower jitter priors
would help; that is a choice for the analysis.

**NUTS start (after NSS).** On `p4_2` `find_start` fails: of the 8 starts five reach `maxiter`
(3000) and the best stops after 62 iterations at ln posterior 121770.3, with a Hessian that is
not positive definite (370 s on the CPU).

- Cause: the unconstrained coordinates have very different scales (Hessian eigenvalues 0.6 to
  7e10), and SciPy's default `ftol` (2.2e-9, relative) stops at a gain of ~3e-4 when |ln
  posterior| is 1.2e5.
- Fix tried on that start: scale every coordinate by its curvature (central differences of the
  gradient), then L-BFGS with `ftol=1e-15`: 122327.7 (+557) in 156 iterations, positive definite
  Hessian; seven more rounds gained nothing. The Hessian from gradient differences took 39 s
  instead of ~160 s.
- NUTS from there: ~3 s per draw during the warmup (4 chains, CPU), so ~2 h for 1000 + 1000
  (*estimated*); from the present start ~36 s for the first 5 draws. Both runs were stopped in
  the warmup: convergence is not checked. Not tried on the random starts.
- `find_start` also serves `fit_many` and the eclipse-map basis (`mapfit.py`).
- Needed for `ln Z` too, as the NUTS + importance sampling check above depends on it.

### 3.23 juliet 2.2.11, and the NUTS start fixed (2027-01-01)

Both approved by the user on 2027-01-01.

**juliet 2.2.11.** The nine failing juliet comparisons of 3.22 came from juliet's corrections, not
from osiris's transit, RV or phase-curve models. osiris now follows 2.2.11 (`pyproject.toml`: the
test extra needs `juliet>=2.2.11`):

- `CeleriteDoubleSHOKernel` (celerite2's `RotationTerm`): `omega2` uses `Q2`. With `Q1` the second
  oscillation was not at `period / 2` (0.633 `period` for Q0 = dQ = 0.1, 0.529 for Q0 = 1, dQ = 5,
  0.504 for Q0 = dQ = 3). celerite2's docstring has `Q1` in that formula, its code `Q2`; that is
  probably where juliet's error came from. `CeleriteTwoSHOKernel` (two independent SHOs) was right.
- `SEKernel`, `M32Kernel`: the variance is no longer multiplied by the number of regressors.
- `ExpSineSquaredSEKernel`: `Gamma` instead of `log(Gamma)`: priors on `Gamma` change meaning.
- `get_quantiles`, `quantile_band`: one place too high in the ordered draws for an even number of
  them (the `evaluate` failures). `bin_data`: the last point of every bin was left out.

Fits with the Matern, exponential, SHO, quasi-periodic (celerite) or two-SHO kernels, or without a
GP, keep their likelihoods. All nine comparisons pass.

**NUTS start** (`samplers/start.py`). The searches from the `nstart` starts are as before. The best
end point is then refined (`_refine`): every coordinate scaled by its curvature, L-BFGS with
`ftol=1e-15`, repeated until a round gains less than 0.01. The Hessian of the Laplace approximation
comes from differences of the gradient (`jax.hessian` is no longer used), and its eigenvalues are
taken in the scaled coordinates. `init='map'` warns when it is not positive definite. blackjax and
numpyro are unchanged. Used by both NUTS samplers, `fit_many`, and (without the warning) the
eclipse-map functions: the draws of a seed differ from those of earlier versions.

Tried on `p4_2` (101 parameters; a gradient takes ~10 ms on this CPU):

- from the prior centre alone: 122327.735 in 8 s; from the end points of the present search, seven
  of eight reach the same 122327.735 (6-43 s each; the eighth ran out of time at 103652). Starting
  from four raw prior draws, plain and scaled rounds in turn also end there, to 0.002 (40-64 s).
  So no second maximum was seen.
- scaled rounds straight from a far prior draw do not work (the curvature there says little), nor
  does whitening with the full Hessian away from the maximum: hence plain L-BFGS first.
- the Hessian from gradients agrees with the exact one to 0.002 (scaled to unit diagonal).
- test density with widths 1e-5 to 1 and a constant of 1.2e5: the old code stops 34 below the
  maximum, 8 standard deviations away; the new one is within 1e-3 standard deviations.

Checks: the whole suite passes, slow tests included (274 tests, among them the nine juliet
comparisons of 3.22); the new warning appears in none of its fits. On `p4_2` through `data.fit`,
the start (8 searches, refinement, Hessian, compilation) takes 267 s with other jobs running and
gives 122327.735 with a positive definite Hessian.

**The dense mass matrix made NUTS slow on `p4_2` (found and fixed).** The first complete run
was stopped after 417 warmup steps (3 h): ~6 s per step up to step 100, ~31 s from there on. blackjax
re-estimates the mass matrix first from 25 draws. With `dense_mass=True` (osiris's default) and 101
parameters that matrix has rank 24; the other directions keep only blackjax's small regularisation,
a width of 0.013 where the whitened posterior has ~1, so the steps are tiny and the trees reach
`max_tree_depth` (1023 leapfrog steps). Reproduced from the same 25 draws per chain (4 chains, CPU,
30 steps or fewer, step size still adapting; *measured*):

| mass matrix | directions narrower than 0.05 | leapfrog steps | time per step |
| --- | --- | --- | --- |
| dense, as now | 77-78 of 101 | 1023 nearly always | ~25 s |
| diagonal (`dense_mass=False`) | 0 | 31-511 | ~10 s |
| dense, `imm_shrinkage_to_previous=ndim` (blackjax option) | 0 | 31-511 | ~5 s |
| none (unit, 100 steps) | - | mostly 15-127 | ~4 s |

Smaller, separate effect: the
posterior of many jitters is flat towards small values with a cliff at large ones, so no single
width fits them (curvature up to ~340 times that at the maximum at the chain starts).

*Fix* (approved by the user, 2027-01-01; only options that osiris passes, blackjax and numpyro are
unchanged):

- `blackjax-nuts` and `fit_many`: one shared warmup (`samplers/nuts.py` `window_adaptation`) with
  `imm_shrinkage_to_previous = ndim`, dense or diagonal. In blackjax since 1.7.0 at the latest, the
  oldest version osiris allows.
- `numpyro-nuts`: no such option, so a diagonal matrix from `DENSE_MAX = 25` free parameters on.
- `dense_mass` is now None by default: dense, except for that numpyro case. True or False is always
  respected. An unfinished `numpyro-nuts` run of 25 or more parameters started before needs
  `dense_mass=True` to continue.

Known widths (60 correlated Gaussian parameters, widths 0.5 to 3, 4 x 2000 draws; *measured*). The
widths are right every time, as the matrix only sets how NUTS moves; with 150 warmup steps the old
dense matrix is never determined:

| | nwarmup | time | leapfrog steps per draw | width / true (mean, min, max) |
| --- | --- | --- | --- | --- |
| blackjax dense, old | 1000 | 3.7 s | 15 | 0.998, 0.975, 1.027 |
| blackjax dense, new | 1000 | 1.7 s | 15 | 1.000, 0.971, 1.028 |
| numpyro dense, old | 1000 | 4.4 s | 15 | 1.003, 0.978, 1.024 |
| numpyro diagonal, new | 1000 | 1.2 s | 27 | 1.000, 0.984, 1.020 |
| blackjax dense, old | 150 | 25.9 s | 1023 | 0.999, 0.974, 1.017 |
| blackjax dense, new | 150 | 1.8 s | 27 | 1.000, 0.978, 1.020 |
| numpyro dense, old | 150 | 31.0 s | 1023 | 1.000, 0.981, 1.021 |
| numpyro diagonal, new | 150 | 1.0 s | 28 | 0.999, 0.979, 1.023 |

Checks: the whole suite passes again, slow tests included (278 tests). `p4_2` with the new code stays
at ~5.5 s per warmup step after step 100 (31 s before the fix).

**Complete `p4_2` NUTS run** (2027-01-01, `blackjax-nuts`, default options, 4 x (1000 + 1000), CPU of
this Mac at low priority; *measured*): 2 h 57 min (start and warmup 1 h 49 min, draws 1 h 07 min, 3.9 s
each), 126 leapfrog steps per draw (at most 511), 0 divergences.

- 69 parameters that are not jitters: R-hat at most 1.005, ESS at least 1567 (bulk) and 1149 (tail).
- Three of the 32 jitters mix poorly: `sigma_w_CH22107` (R-hat 1.043, ESS 76 bulk, 33 tail),
  `sigma_w_CH102` (1.015, 299, 202), `sigma_w_CH22102` (1.002, 1007, 354). Their posteriors have a peak
  at 120-140 ppm and a flat tail down to the prior limit of 0.1 ppm that the chains rarely visit
  (0.4 to 21% of the draws of a chain). The planet parameters do not care: between draws with and
  without one of the three in its tail (below 30 ppm) their means differ by at most 0.05 sd.
- **`ln Z` by importance sampling fails here**: two seeds give 121892.7 and 121896.5 with an effective
  sample size of 1-2 of 40000 and Pareto k of 9 and 17 (reliable: below 0.7). The proposal does not
  fit 32 such jitters. So the check of NSS planned in 3.22 needs another method (`blackjax-smc`,
  a better proposal, or NSS runs with more slice moves).
