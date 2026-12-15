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
