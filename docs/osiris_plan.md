# osiris: a standalone JAX fitter for light curves and radial velocities

Plan written 2026-12-15 in the jstark repository and copied into the osiris
repository (`docs/plan.md`), to be carried out by Claude Code there. Read all
of it before you start. Decisions taken with the user are in section 13.
Anything that comes up and is not settled here is the user's call. Ask first.

---

## 0. How to use this document

- **What this is.** jstark is a JWST time-series reduction package
  (https://github.com/Jayshil/jstark, public). Its fitting stage
  (`jstark/fitting/`) has two back ends: juliet (dynesty and other samplers)
  and an optional JAX back end (`jstark/fitting/jaxfit/`). The JAX back end
  reproduces juliet's models exactly and adds eclipse mapping, extra GP
  kernels, checkpoints and batched fits. This project lifts the JAX back end
  out into a general-purpose package, **osiris**. Its front end works like
  juliet's (`load` and `fit`, dicts keyed by instrument, juliet's parameter
  names). Nothing in it is specific to JWST.
- **Where the jstark source is: a reference clone, not the user's disk.** The
  user's own jstark checkout is on an external SSD that is often unplugged.
  Do not use it. Clone jstark from GitHub at the commit this plan was written
  against, **outside the osiris repository**, and only read from it:

  ```bash
  git clone https://github.com/Jayshil/jstark.git ~/Documents/Codes/jstark-ref
  git -C ~/Documents/Codes/jstark-ref checkout 4b13bd29a54c157889592c8f6f48004709e77ca5
  ```

  Ask the user before cloning if `~/Documents/Codes/jstark-ref` is not where
  they want it. In this document **`<jstark>` means that clone**: every path
  such as `<jstark>/jstark/fitting/jaxfit/model.py` or a bare
  `jaxfit/model.py`, `fit.py:1541` or `plots.py:477` is relative to it, with
  line numbers valid at commit `4b13bd2`. If the user later updates jstark,
  check out the new commit and recheck line numbers. Never commit the clone or
  any jstark file into osiris except the code you deliberately port.
- **Source of truth.** Copy code from `<jstark>`; do not rewrite it from
  memory, and never modify the clone. Keep a short note of the jstark commit each ported module came from
  (module docstring or `docs/notes.md`).
- **Background reading.** `<jstark>/docs/MD/fitting_notes.md`, sections
  5.10-5.23: the JAX back end, samplers, GP kernels, the evidence (lnZ) bias
  studies and eclipse maps. Everything this plan cites as "notes 5.x" is
  there. The docstrings in `<jstark>/jstark/fitting/jaxfit/*.py` are precise
  and up to date. Some notes mention scripts and data on the user's SSD. They
  are not needed.
- **juliet source for reference** (front-end conventions, file formats): in
  the osiris env after installing the test extra
  (`python -c "import juliet, os; print(os.path.dirname(juliet.__file__))"`),
  or https://github.com/nespinoza/juliet at v2.2.10 (`fit.py`: `load`, `fit`,
  `model.evaluate_model` around line 2669; `utils.py`: `read_data` ~706,
  `readpriors` ~786, `get_phases` ~955, `bin_data` ~1007, `writepp` ~1046).
  juliet is MIT licensed. Copying a few small utilities with attribution is
  fine; osiris must not import juliet at run time.
- **Working style the user expects.** Plan first, one phase at a time, and
  review with the user after each phase. Validate numerically against
  references. Record decisions and results in a `docs/notes.md` in the new
  repository, in the style of jstark's `fitting_notes.md`. Commit only when the
  user asks.
- **Machine safety.** The user's Mac crashed when several heavy jobs ran in
  parallel. Run tests and fits one at a time, with at most 4 worker processes.
  Chunk large vmapped evaluations (jstark caps them at about 2e6 model
  elements per chunk). Never build huge NumPy arrays in one go (one positivity
  check of 4e5 draws x 16200 grid points needed ~50 GB and had to be stopped).
- **Where things live.** The osiris repository is created by the user,
  probably under `/Users/jaspa/Documents/Codes/` (decided D12, section 13).
  The jstark reference clone sits next to it, not inside it.

---

## 1. Name (decided D0, 2026-12-15): **osiris**

Named after **HD 209458 b**, nicknamed "Osiris". It was the first exoplanet
seen to transit and the first with a detected atmosphere. Osiris is also the
Egyptian god.

- **Import name:** `osiris`.
- **PyPI name (decided 2026-12-15): `osiris-exo`.** `osiris` itself is taken
  on PyPI (version 1.4). In `pyproject.toml`, set `name = "osiris-exo"` with
  the package `osiris`, so users run `pip install osiris-exo` and then
  `import osiris`. Use `osiris-exo` in install instructions and optional
  extras (e.g. `pip install "osiris-exo[test]"`).
- **Name clashes to know about:** OSIRIS is also an instrument on Keck and on
  GTC; GTC/OSIRIS is used for exoplanet transmission spectra. The README
  should say in one line that this package is not related to them.

---

## 2. Goals and non-goals

**Goals**
1. A juliet-like front end: `dataset = osiris.load(priors=..., t_lc=..., y_lc=...,
   yerr_lc=..., t_rv=..., ...)`, then `results = dataset.fit(sampler='blackjax-nuts')`.
   Data are dicts keyed by instrument. Priors are a dict or a prior file in
   juliet's format. Parameter names follow juliet exactly, so sharing across
   instruments works the same way (`q1_TESS_CHEOPS`, `p_p1_NRS1`, `sigma_w_TESS`).
2. Every model in jstark's JAX suite: transits (all limb-darkening laws),
   eclipses, joint transit + eclipse, Cowan & Agol and sinusoidal phase curves,
   light-travel delay, supersampling, dilution, several planets, all orbit
   parametrisations (`a`/`rho`, `b`/`r1,r2`, `ecc,omega`, `secosomega`,
   `ecosomega`), eclipse mapping (pixels and eigenmaps), and Keplerian RVs with
   trends.
3. Systematics like juliet: linear regressors, GPs (every juliet kernel plus
   the two JAX-only ones), and the user's own non-linear functions, for light
   curves **and** RVs. Exponential ramps stay as a osiris extension,
   switched on by their priors (D9, section 3.5).
   GP hyperparameters can be shared by several instruments through juliet's
   naming: `GP_sigma_TESS51_TESS91` is one parameter used by both
   instruments, each of which keeps its own GP. This already works for light
   curves (`models/gp.py` `find_kernel` matches the instrument against every
   name part after the variable) and must work for RVs too.
4. Samplers: `blackjax-nuts`, `numpyro-nuts`, `blackjax-nss`. Keep the
   design open for more.
5. Results like juliet's: `results.posteriors['posterior_samples']`,
   `results.lc.evaluate(...)`, `results.rv.evaluate(...)`, plus jstark's
   extras: sampler diagnostics, summaries, residual noise, model comparison
   (BIC, importance-sampling lnZ), map posteriors and plots.
6. Re-runs are safe: the folder fingerprint and `overwrite` semantics of
   jstark, and checkpoint/resume.

**Non-goals (v1)**
- No juliet or dynesty back end. JAX samplers only.
- No JWST data products (`LightCurves`, white light, channels, common mode).
  Users bring arrays.
- No `BroadbandFit` / `SpectroscopicFit`. Batched fits of many light curves
  are an optional later phase (Phase 7).
- Not in v1 unless the user asks: catwoman, kelp and Lambertian phase curves.
- **No global models (decided by the user, 2026-12-15).** juliet's global GPs
  (`GP_<var>_lc`, `GP_<var>_rv`: one GP over all instruments' residuals
  together) and other global models are rarely used and are out of scope.
  Keep `JaxModel._check_supported` rejecting them with a clear message. Not
  the same thing as one kernel per instrument with shared hyperparameters
  (goal 3), which is in scope.

---

## 3. The front end (juliet parity)

### 3.1 `osiris.load`

Same keywords as `juliet.load` (2.2.10) where they make sense:

```python
dataset = osiris.load(
    priors=priors,                       # dict, or a juliet prior file (also priorfile=)
    t_lc={'TESS': t1, 'NRS1': t2}, y_lc={...}, yerr_lc={...},
    t_rv={'HARPS': t3}, y_rv={...}, yerr_rv={...},
    linear_regressors_lc={'NRS1': X},    # (n, k) arrays, per instrument
    GP_regressors_lc={'TESS': t1},       # 1D (celerite kernels) or (n, k) (george kernels)
    linear_regressors_rv={...}, GP_regressors_rv={...},
    non_linear_functions={'NRS1': {'function': f, 'regressor': x}},   # f(x, params) in jax.numpy
    ld_laws='quadratic',                 # or 'TESS-quadratic,NRS1-power-2' (juliet string) or a dict
    lc_instrument_supersamp=['TESS'], lc_n_supersamp=[10], lc_exptime_supersamp=[0.0208],
    lcfilename=None, rvfilename=None,    # juliet's ASCII files
    GPlceparamfile=None, LMlceparamfile=None, GPrveparamfile=None, LMrveparamfile=None,
    out_folder='fit', input_folder=None, verbose=True,
    # osiris extensions (from jstark):
    groups={'TESS': ['TESS51', 'TESS91']},
    planet_map=None,                     # EclipseMap / EigenMap (eclipse mapping)
    extra_loglikelihood=None,            # see 8.5
)
```

What `load` does:
- Checks instrument names. jstark `lightcurve.check_name` rules: letters and
  digits only. No `_`, because juliet splits parameter names on it. No `-`,
  because LD laws are written `inst-law`. A name must not equal a parameter
  part (`p1`, `q1`, `w`, `theta0`...).
- Takes fluxes as given: **no normalisation by default** (decided D3, as in
  juliet; jstark's `BroadbandFit` divided by the median).
- Takes linear regressors raw: **no standardisation by default** (decided D3;
  jstark standardised them). An opt-in `standardise_lm=True` may stay; it
  stores the means and standard deviations for the summary.
- Every prior the model needs must be given (decided D2, as in juliet). If any
  are missing, `load` (or at the latest `fit`, before the folder is touched)
  stops with an error that lists every missing name: `mflux_<inst>`,
  `sigma_w_<inst>`, `mdilution_<inst>`, `theta<i>_<inst>`, ramp parameters,
  GP variables, `mu_<rvinst>`, map parameters, ... Nothing is added silently.
  The list of names a model needs comes from `JaxModel._dataset_config` and
  `_rv_setup`, which already raise on the first missing one; collect them all
  instead. jstark's default values (`priors.DEFAULT_NUISANCE`, `_ramp_defaults`,
  `_gp_defaults`) may go into the error message as suggestions.
- Drops non-finite points per instrument and warns.
- **Sorts an instrument by its 1D GP regressor** when it is not sorted
  (celerite kernels need sorted input; jstark `fit.py:943-949`). Keeps the
  permutation so that `evaluate` and residuals can map back to the input order.
- Expands groups (`priors.expand_group_priors`, `expand_group_options`).
- Expands map priors (`maps.expand_map_priors`).
- Writes the inputs into `out_folder` as plain text in juliet's column formats
  (`lc.txt`, `rvs.txt`, `priors.txt`, `LM_lc_regressors.txt`,
  `GP_lc_regressors.txt`, ...; section 7 item 7) so that
  `osiris.load(input_folder=...)` rebuilds the dataset, as in juliet.
- Builds a `model_report` (which instrument gets a transit, eclipse, phase
  curve or map) and prints it when `verbose`.

### 3.2 `dataset.fit`

```python
results = dataset.fit(sampler='blackjax-nuts',          # 'numpyro-nuts', 'blackjax-nss'; '_' accepted
                      overwrite=False,
                      light_travel_delay=False, stellar_radius=None,   # juliet model options
                      ecclim=1., pl=0., pu=1., ta=None,
                      nchains=4, nwarmup=1000, nsamples=1000, seed=0, target_accept=0.9,
                      max_tree_depth=10, dense_mass=True, chain_method='vectorized',
                      init='map', nstart=8, progress=True, checkpoint_every=600.)
```
- NSS options: `nlive` 500 (juliet's `n_live_points` is accepted),
  `num_delete` (nlive/10), `num_inner_steps` (5 x dim), `dlogz` 0.01,
  `max_steps`, `nsamples`, `seed`, `progress`, `checkpoint_every`.
  Defaults: `jaxfit/samplers.py:41-48`.
- Model options from juliet: `light_travel_delay`, `stellar_radius`,
  `ecclim`, `pl`, `pu`, `ta`.
- `ta` default: the middle of the RV times (jstark), not juliet's fixed
  2458460 (decided D6).
- juliet-only options (`nthreads`, `dynesty_*`, `nwalkers`...) raise a clear
  `TypeError`. jstark only warned, because its users switched between back
  ends; osiris has no other back end (decided D7).
- Unknown options and unsupported features raise **before** the folder is
  touched (jstark `_jax_prepare` order).

### 3.3 Results (`osiris.fit`, the juliet `fit` object analogue)

- `results.posteriors`: juliet's dict, `{'posterior_samples': {name: array,
  'loglike': array}, 'lnZ', 'lnZerr'}` (lnZ for NSS only).
- `results.lc.evaluate(instrument, parameter_values=None, all_samples=False,
  nsamples=1000, return_samples=False, t=None, GPregressors=None,
  LMregressors=None, return_err=False, alpha=0.68, return_components=False,
  evaluate_transit=False)`: juliet's signature (`juliet/fit.py:2669`). Same for
  `results.rv.evaluate`. Build them on `JaxEvaluator` (`jaxfit/evaluate.py`),
  which already gives full models, planet-only models at any times, linear
  models and GP predictions with bands.
- osiris extras, ported from `BroadbandFit` (`jstark/fitting/fit.py`):
  `summary()` (fitted, fixed and derived rows, `fit.py:1541`), `diagnostics()`
  (sampler: R-hat, ESS, divergences, tree depth; `JaxResults.diagnostics`),
  `report()`, `noise()` (p2p, error, jitter, red-noise beta per instrument;
  jstark's `BroadbandFit.diagnostics`, `fit.py:1857`), `residuals(inst,
  components=True)`, `rv_residuals`, `rv_noise`, `phase_curve(suffix)`,
  `model_comparison()` (`fit.py:1686`), `planet_map()`, `plots()`.
- `osiris.fit.load(out_folder, non_linear_functions=None)` reloads a finished
  fit (jstark `BroadbandFit.load` / `_load_jax`, `fit.py:1354-1500`).
  User-defined functions must be passed again.

### 3.4 Parameter names

Keep juliet's names unchanged. The name resolution is already implemented in
`JaxModel` (`_matches`, `_planet_suffix`, `_dataset_suffix`,
`_dataset_config`):
- Planets: `P_p1`, `t0_p1`, `a_p1` or `rho`, `b_p1` / `p_p1` or `r1_p1, r2_p1`,
  `ecc_p1, omega_p1` or `secosomega_p1, sesinomega_p1` or `ecosomega_p1,
  esinomega_p1`, `K_p1`, `fp_p1`, `t_secondary_p1`, `C1_p1`..`D2_p1`,
  `phaseoffset_p1`.
- Per instrument or shared: `p_p1_inst[_inst2]`, `fp_p1_inst`,
  `q1_inst[_inst2]`, `q2_...`, `u1/u2/c1-c4` forms, `mdilution_inst`,
  `mflux_inst`, `sigma_w_inst` (ppm for light curves, RV units for RVs),
  `theta<i>_inst`, `GP_<var>_inst`, `mu_inst` (RV offsets), `rv_slope`,
  `rv_quad`, `rv_intercept`.
- Transit model rule (juliet): an instrument gets a transit only when a
  `q1`/`u1`/`c1` prior names it.
- osiris extensions: ramp parameters (section 3.5),
  map parameters `pix<k>_p1[_inst]` or `fmap_p1`, `eig<k>_p1`, group names.
- Prior distributions (`jaxfit/priors.py:39`): `fixed`, `uniform`,
  `loguniform` (alias `jeffreys`), `normal`, `truncatednormal`, `beta`,
  `exponential` (juliet's gamma form), `modjeffreys`, `lognormal`
  (hyperparameters = mean and sd **of the value**).

### 3.5 Exponential ramps (decided D9)

No `ramps=` keyword: an instrument gets a multiplicative ramp when its ramp
priors are given.
- One term: `rampamp_<inst>` and `ramptau_<inst>`:
  `1 + A exp(-x / tau)`.
- Several terms: `rampamp1_<inst>`, `ramptau1_<inst>`, `rampamp2_<inst>`,
  `ramptau2_<inst>`, ... (any number):
  `1 + sum_k A_k exp(-x / tau_k)`.
- `x` is the time since the first point of the instrument (days).
- Shared names work as for every parameter (`ramptau_V1_V2`, or a group name).
- Errors, all raised together with the other prior errors:
  - an amplitude without its timescale, or the reverse;
  - the unnumbered form mixed with the numbered form for one instrument;
  - gaps in the numbering (`rampamp1`, `rampamp3`).

jstark's `ExpRamp` (`fit.py:127`) reads the old names (`rampamp`, `ramp2amp`)
and takes the number of terms from `BroadbandFit(ramp=...)`. Rewrite it to
find the terms from the priors with the rules above, and change
`JaxModel._ramp_names`, `self.ramps` and the ramp part of `_non_linear` to
match.

**A ramp and a non-linear function on the same instrument (decided
2026-12-15): both kinds are allowed.** jstark refused a ramp with an *additive*
function because juliet allows only one non-linear function per instrument
(`fit.py:451-455`). The JAX model has no such limit, so drop that check. The
model is:
- multiplicative function: `(M_diluted + linear) * ramp * f`;
- additive function: `(M_diluted + linear) * ramp + f`;
- no function: `(M_diluted + linear) * ramp`.

So the ramp always multiplies the astrophysical and linear part. Split
`JaxModel._non_linear` into a ramp term and a function term to do this; it
returns `ramp * f` now, under one `multiplicative` flag. Planet-only models in
plots divide out the ramp and remove the function in both cases. Test all
three forms against a direct NumPy evaluation.

---

## 4. What exists, and where

Status: **copy** = move with import fixes only; **adapt** = move and change the
interface; **new** = write.

| Feature | Source (jstark) | Status |
| --- | --- | --- |
| Priors, transforms, densities (`PriorSet`, softplus option) | `jstark/fitting/jaxfit/priors.py` | copy |
| Orbit geometry (batman conventions, Kepler, t_secondary, r1/r2, rho, RV Keplerian, light-travel times) | `jaxfit/orbit.py` | copy |
| Limb-darkening laws, transit, eclipse, Cowan & Agol, sine phase curve | `jaxfit/planet.py` | copy |
| GP kernels (all juliet celerite/george kernels, SHO-rho, two-SHO, relabel) | `jaxfit/gp.py` | copy |
| Starry map model, windows, rotational flux | `jaxfit/emap.py` | copy |
| Full model + likelihood (`JaxModel`) | `jaxfit/model.py` | adapt (RV systematics, inputs, collect missing priors) |
| NUTS (blackjax, numpyro), NSS, L-BFGS start, Laplace whitening | `jaxfit/samplers.py` | copy |
| Results, R-hat/ESS, save/load, keep mask | `jaxfit/results.py` | adapt (file names) |
| Posterior models for results/plots | `jaxfit/evaluate.py` | adapt (juliet `evaluate` API) |
| Checkpoint/resume | `jaxfit/checkpoint.py` | adapt (file name) |
| BIC, max lnL, importance-sampling lnZ | `jaxfit/evidence.py` | copy |
| Batched fits (vmapped NUTS over many fits) | `jaxfit/batch.py` | optional, Phase 7 |
| GPU/CPU benchmark | `jaxfit/benchmark.py` | adapt, Phase 7 |
| Maps: `EclipseMap`, `EigenMap`, `eigen_basis`, `MapPosterior`, `MapCube`, priors helpers | `jstark/fitting/maps.py` | adapt (`map_from_fit`) |
| Map plots | `jstark/fitting/mapplots.py` | adapt (takes a results object) |
| Prior parsing, groups, nuisance defaults, model report, priors text | `jstark/fitting/priors.py` | adapt (no juliet import) |
| `ExpRamp`, `NonLinear`, function fingerprint (`_describe_function`), `posteriors_to_text`, `red_noise_beta`, `jax_sampler_name` | `jstark/fitting/fit.py:56-270` | adapt |
| Front end: fingerprint, folder check, overwrite, input/record files, eigenmap reference and selection, positivity (reject + lnZ correction), summary, noise, residuals, model comparison, load | `jstark/fitting/fit.py` (`BroadbandFit`) | adapt into `load` / `fit` |
| Plots (full model, phase-folded, GP, RV, Allan deviation, corner) | `jstark/fitting/plots.py` (`julietPlots`) + `evaluators.median_or_fixed` | adapt (remove juliet) |
| Plot style | `jstark/plotting.py` (`styled`, `PALETTE`, `INK2`, `MUTED`, `WIDTH`) | copy the parts used |
| Helpers: `t14`, `b_to_inc`, `inc_to_b`, `rho_to_ar`, `cowan_agol`, `phase_curve_quantities`, `lcbin`, `pipe_mad`, `fake_allan_deviation`, `corner_plot` | `jstark/fitting/utils.py` | copy the subset |
| p2p scatter | `jstark/extraction/metrics.py` (`p2p_sigma`) | copy |
| GPs / linear models on RVs (per instrument, hyperparameters shareable) | none (`JaxModel` raises) | **new** |
| RV plots: `full_model_rv`, `phase_folded_rv`, GP and Allan plots of RVs | `plot_rv` (one combined figure) | **new** (split and extend, Phase 4) |
| juliet `evaluate` API, ASCII readers/writers, `writepp` replacement, `get_phases`, `bin_data` | juliet (MIT) | **new** (port small parts) |
| TTVs (`dt_p1_inst_n`, `T_p1_inst_n`) | none (raises) | **new, optional** (D5) |

Not carried over: `lightcurve.py`, `spectroscopic.py`, `evaluators.JulietEvaluator`,
everything juliet-specific in `fit.py` (`load_juliet`, `_check_juliet_kernels`,
`_check_eclipse_timing`, `JULIET_FILES`), `channel_priors`, common-mode code,
`utils.make_psd`, `psd_fitting_kernel`, `BrightnessTemperatureCalculator` (the
maps have their own `brightness_temperature`).

---

## 5. Package layout

```
osiris/
  pyproject.toml          # see section 11
  README.md, LICENSE      # GPL-3.0-or-later (decided D1)
  docs/notes.md           # development notes (decisions, results), like fitting_notes.md
  src/osiris/
    __init__.py           # enables jax_enable_x64 FIRST; exports load, fit, EclipseMap, EigenMap, ...
    load.py               # class load (inputs, checks, files, model report)
    fit.py                # class fit (sampler dispatch, folder/fingerprint/overwrite, results methods, load)
    evaluate.py           # LCModel / RVModel: juliet-style evaluate(); built on the evaluator
    priors.py             # parsing + groups + defaults helper + text; juliet prior-file reader
    distributions.py      # PriorSet (from jaxfit/priors.py)
    io.py                 # juliet-format text readers/writers, posteriors.txt writer
    models/
      orbit.py  planet.py  gp.py  emap.py
      systematics.py      # ExpRamp, NonLinear, function fingerprint
      model.py            # JaxModel
    samplers/
      __init__.py         # run_sampler, OPTIONS, NSS_OPTIONS, names
      nuts.py  nss.py  start.py (find_start, laplace_covariance)  checkpoint.py  batch.py (Phase 7)
    results.py            # JaxResults
    evidence.py
    maps.py  mapplots.py
    plots.py  style.py
    utils.py              # t14, b_to_inc, rho_to_ar, phase_curve_quantities, get_phases, bin_data, p2p, red_noise_beta, ...
    benchmark.py          # Phase 7
  tests/
  examples/               # small scripts or notebooks mirroring juliet's tutorials
```

`samplers.py` is a single 609-line module in jstark. Splitting it is optional.
Do it only if it stays a pure move.

---

## 6. Couplings to cut (exact)

| In | Import | Replace with |
| --- | --- | --- |
| `jaxfit/samplers.py:29` | `from ..fit import JAX_SAMPLERS, jax_sampler_name` | constants in `osiris/samplers/__init__.py` |
| `jaxfit/model.py:129` | `from ..maps import EclipseMap` | `osiris.maps` |
| `jaxfit/model.py:311` | `from ..fit import ExpRamp` | `osiris.models.systematics.ExpRamp` |
| `jaxfit/gp.py:63` | `from ..priors import JAX_ONLY_GP` | define in `models/gp.py` (no jax import needed for the dict; keep it importable without jax) |
| `jaxfit/priors.py:34` | `from ..priors import lognormal_log_parameters` | `osiris.priors` |
| `jaxfit/batch.py:37` | private names of `samplers` | `osiris.samplers` |
| `maps.py:93, 531, 703` | `.jaxfit.emap` | `osiris.models.emap` |
| `maps.map_from_fit` | uses `fit.planet_maps`, `fit.jax_model`, `fit.evaluator` | same attributes on `osiris.fit` |
| `jstark/fitting/priors.py:131` | `.lightcurve.check_name` | copy `check_name` into `osiris.priors` |
| `jstark/fitting/priors.py:117` | `juliet.utils.readpriors` | own reader in `osiris.io` (port juliet `utils.py:786`) |
| `fit.py:64` | `juliet.utils.writepp` | own writer (port juliet `utils.py:1046` with derived rows `p_`, `b_`, `inc_`, `a_`, `ecc_`, `omega_`) |
| `plots.py:14,33,445,473` | `juliet.utils.bin_data`, `get_phases`, `juliet.load` | `osiris.utils` |
| `plots.py:16` | `..plotting` | `osiris.style` |
| `fit.py:30` | `..extraction.metrics.p2p_sigma` | `osiris.utils.p2p` |
| `evaluators.py:186` | `.fit._without_non_linear` (juliet path) | not needed (JAX path only) |

Every jstark docstring reference to `BroadbandFit`, `jstark` or juliet must be
reworded.

---

## 7. Behaviour changes versus jstark's `BroadbandFit`

1. **No juliet back end.** Drop `_check_eclipse_timing`. It refused a fixed
   `t_secondary` with a varying orbit because of a batman bug (notes 5.3,
   5.15). The JAX model places such an eclipse correctly; add a test that a
   fixed `t_secondary` with free `a`, `b` puts the eclipse at `t_secondary`.
   Keep the rule that eclipses need `t_secondary` unless `light_travel_delay`
   is on (the eclipse time then follows from the orbit).
2. **`C2`/`D2`:** jstark added them fixed at 0 because juliet reads them
   always. Let `JaxModel` treat a missing `C2`/`D2` as 0 instead of adding
   priors.
3. **`fp` without a prior:** juliet then uses 100 ppm (`model.py:269, 454`).
   Raise an error instead (decided D8), listed with the other missing priors.
4. **Nuisance priors** (`mflux`, `sigma_w`, `mdilution`, `theta`, ramps, GP
   variables, RV offsets and jitters): jstark added them silently. **Decided
   (D2): missing priors stop the fit with an error listing all of them**, as
   juliet does (see 3.1). Do not port `build_priors`' adding logic or the
   `gp_kernel` default-kernel option. A helper that returns suggested defaults
   for the user to merge in by hand is optional; ask in Phase 1.
5. **Normalisation and standardisation: off by default** (decided D3); see 3.1.
6. **BJD check:** jstark refused times that were not full JDs (`check_bjd`).
   Drop it; times are the user's business (juliet). Keep the warning about
   long cadences without supersampling (`fit.py:975-979`).
7. **File names (decided D4): plain names, no package prefix.** Readable text
   files end in `.txt`: `lc.txt`, `rvs.txt`, `priors.txt`,
   `posteriors.txt` (median and 68% intervals, juliet's `posteriors.dat`
   layout), `LM_lc_regressors.txt`, `GP_lc_regressors.txt` (and the `_rv`
   ones). The posterior draws go in **`posteriors.npz`** (juliet uses
   `*.pkl`, so the two kinds of folder cannot be confused). Other files:
   `fit.json` (record and fingerprint), `inputs.npz`, `priors.json`,
   `sampler_diagnostics.ecsv`, `summary.ecsv`, `noise.ecsv`,
   `checkpoint.pkl`, `model_comparison.json`, `nonlinear.npz`. Keep one list
   of them in the code (as jstark's `JSTARK_FILES`) for `overwrite=True` and
   the folder check.
8. **`overwrite`:** keep jstark's semantics.
   `False` (default) loads an identical finished fit, continues an unfinished
   checkpoint of the same options, and raises for a different fit in the
   folder. `True` deletes osiris's files and refits. The fingerprint covers
   data, regressors, priors, LD laws, ramps, supersampling, RVs, non-linear
   functions (source and closure values) and maps (without the eigen basis).

---

## 8. New code

### 8.1 RV systematics (Phase 3)
`JaxModel._rv_setup` raises for `GP_*_<rvinst>` and `theta*_<rvinst>`
(`model.py:717-721`). Add:
- linear regressors per RV instrument: `+ X @ theta` (juliet: `theta<i>_<inst>`);
- GPs per RV instrument with every kernel of `models/gp.py`. The RV jitter
  goes on the diagonal (`err^2 + sigma_w^2`), as for light curves. Reuse the
  light-curve machinery (`find_kernel`, `build_kernel`, `scale_input`,
  `check_sorted`, `relabel`, sorting by the GP regressor in `load`), so that
  hyperparameters shared by several RV instruments (`GP_sigma_HARPS_ESPRESSO`)
  work in the same way;
- `non_linear_functions` for RVs. juliet 2.2.10 may not have these: check
  `juliet/fit.py` before deciding, and ask if absent.

### 8.2 One GP kernel for several instruments (no new model code)
The user wants the same kernel on several instruments, with hyperparameters
shared where they choose: e.g. `GP_sigma_TESS51_TESS91`, `GP_rho_TESS51_TESS91`
(one amplitude and timescale; each sector has its own GP over its own
residuals), or a shared `GP_rho_...` with a separate `GP_sigma_<inst>` per
instrument. This is juliet's naming. It already works for light curves (used
for two TESS sectors in jstark's WASP-39 b joint fit, notes 5.9) and needs no
new model code; groups shorten the names (`groups={'TESS': [...]}` ->
`GP_rho_TESS`). Tasks: make it work for RV instruments (8.1); test that
sharing gives one parameter in the posteriors and the same log-likelihood as
separate GPs with equal values; document it in the user guide. Global GP
models (one GP over the combined residuals of all instruments) are out of
scope (section 2).

### 8.3 juliet-style `evaluate` (Phase 1)
Map juliet's arguments onto the evaluator:
- `t=` new times. Planet models at any times already exist
  (`JaxModel.planet_model`). Systematics at new times need `LMregressors=` and
  `GPregressors=`, as in juliet. The GP prediction at new inputs is
  `JaxModel.gp_predict`.
- `return_err` / `alpha`: quantile band over draws.
- `return_components`: dict of per-planet models (juliet's `transit`
  component = `1 + sum(planet_i - 1)` before dilution; see notes 5.11).
- `evaluate_transit=True`: planet-only model.
- `all_samples`, `nsamples`, `return_samples`, `parameter_values`.

### 8.4 I/O (Phase 1)
juliet ASCII readers and writers for light curves (`t f ferr inst`), RVs,
linear and GP regressor files, and prior files (name, distribution,
comma-separated hyperparameters). Port `read_data` and `readpriors` from
juliet `utils.py`; check the exact formats there. Write the posteriors file
(`posteriors.txt`) in the layout of juliet's `posteriors.dat`, keeping jstark's fallback to
percentiles when there are too few draws (`fit.py:56-82`).

### 8.5 `extra_loglikelihood` (Phase 6, decided D5: in scope)
juliet accepts a function added to the log-likelihood. Here it is a JAX
function `f(params) -> scalar` (params: the dict of all parameter values),
added inside `_log_likelihood` so that gradients and every sampler see it. It
goes into the fingerprint like non-linear functions (`_describe_function`).
Useful for priors on derived quantities.

### 8.6 TTVs (Phase 6, decided D5: in scope)
juliet's `dt_p1_<inst>_<n>` (per-transit shifts) and `T_p1_<inst>_<n>`
(per-transit times). Each point needs its transit number, then `t0` is
shifted per transit inside `orbit.sky_separation`. Follow juliet's
conventions exactly (read `juliet/fit.py`): how transit numbers are counted,
how `P` and `t0` are then defined, and how eclipses and RVs see the TTVs.
Validate against juliet's log-likelihood at prior draws.

### 8.7 Non-linear functions on RVs (Phase 6, decided D5: in scope)
`non_linear_functions` keyed by RV instruments, same form as for light curves
(`{'function': f, 'regressor': x}`, `f` in `jax.numpy`, additive by default,
`multiplicative` option). Check juliet's `fit.py` for whether and how it
supports them, and copy its convention if it does.

---

## 9. Phased plan (review with the user after each phase)

**Phase 0: scaffold and verbatim move.** Create the repository and
`pyproject.toml`; copy the modules of section 4 (copy/adapt) and fix imports
(section 6) without changing behaviour. Make `osiris/__init__.py` turn on
`jax_enable_x64` before anything imports `jax.numpy`. Port the model-level
tests that build a `JaxModel` directly (section 10). *Done when* every
ported model test passes, with juliet reference tests skipped when juliet is
missing and passing when it is installed.

**Phase 1: front end.** `load`, `fit`, results object, folder, fingerprint,
overwrite, checkpoint/resume, `summary`, `diagnostics`/`report`, `noise`,
`residuals`, `posteriors.txt`/`priors.txt`/`posteriors.npz`, text I/O,
`lc.evaluate`/`rv.evaluate`, `fit.load`. Behaviour changes of section 7.
*Done when* a synthetic transit (two instruments, shared `p`, separate LD,
linear regressor, ramp) and an RV-only two-planet fit recover the truth with
all three samplers, reload gives identical posteriors and models, an identical
refit loads instead of rerunning, a changed fit raises, and an interrupted run
resumes with the same draws.

**Phase 2: juliet parity checks on light curves.** Shared parameters and
groups. Eclipses, transit + eclipse, phase curves, light-travel delay,
supersampling, dilution, several planets, all parametrisations, every LD law,
every GP kernel, non-linear functions. Most of this is ported tests; the work
is going through the juliet front end. *Done when* the jstark-vs-juliet
reference tests pass through `osiris.load`/`fit` (where they need juliet:
optional extra).

**Phase 3: RV systematics and shared GP kernels** (section 8.1-8.2). *Done
when*:
- RV linear models and per-instrument RV GPs (every kernel, hyperparameters
  shared across instruments or not) match juliet's log-likelihood at 20-40
  prior draws, as `test_gp_kernels_against_juliet` does for light curves
  (give radvel a converged Kepler solver, see 12.7);
- a shared-hyperparameter test passes for light curves and RVs (one posterior
  column; same lnL as separate GPs with equal values);
- a synthetic joint transit + RV fit with a stellar-activity GP on two RV
  instruments that share its hyperparameters recovers the truth.

**Phase 4: plots.** Port `julietPlots` (`jstark/fitting/plots.py`) onto the
evaluator only (no juliet), as a class returned by `results.plots()`. Every
plot jstark.fitting has must be there, with the same options. RV counterparts
of the light-curve plots are new:

| Plot | Source | Notes |
| --- | --- | --- |
| `full_model_lc` | `plots.py:191` | data, full model (median, band, random draws), residuals, per instrument |
| `phase_folded_lc` | `plots.py:477` | transit, eclipse and phase-curve panels, `highres`, `window`, binning (`pycheops_binning`, `nos_bin_tra`, `nos_bin_pc`), `one_plot`; uses `detrend_data` / `detrend_model` (planet-only, ramps and non-linear terms divided out) |
| `plot_gp` | `plots.py:1279` | GP component vs its regressor, `highres`, `one_plot` |
| `compute_gp_model` | `plots.py:1534` | GP prediction at the posterior medians or given values |
| `plot_fake_allan_deviation` | `plots.py:1063` | rms vs bin size of the residuals; fix the "invalid value encountered in scalar divide" warning (notes 5.13) |
| `plot_corner` | `plots.py:1134` | `planet_only`, `param_list`; needs `corner` |
| `plot_rv` | `plots.py:288` | keep the combined overview (time series + folded orbit per planet) |
| `full_model_rv` | **new** | RV data per instrument (offsets removed), full model (Keplerians + trend + linear + GP) with band and draws, residuals; like `full_model_lc` |
| `phase_folded_rv` | **new** | per planet: data minus offsets, trend, linear model, GP and the other planets, folded on that planet's orbit, with the Keplerian and its band, binned points, residuals; like `phase_folded_lc` |
| `plot_gp` / `compute_gp_model` for RV instruments | **new** | same functions, accepting RV instruments |
| `plot_fake_allan_deviation` for RV residuals | **new, optional** | ask; sparse RV sampling makes it less useful |
| map plots (`plot_map`, `plot_map_summary`, `plot_disk`, `plot_hotspot`, `plot_lon_profile`, `plot_eclipse_signal`) | `mapplots.py` | Phase 5 |

Leave out the `MapCube` plots (`plot_hotspot_spectrum`, `plot_map_grid`,
`plot_longitude_spectra`): they belong to spectroscopic maps (Phase 7 if
wanted). Keep jstark's plot fixes (notes §4, 5.13): `_bin_data` for windows
with few points, `_robust_ylim`, the eclipse phase from the fitted or
computed `t_secondary`, planet-only models with ramps and non-linear
functions switched off, and the GP that is not double-counting `sigma_w`.
Also fix the open item from jstark (notes §6): the `phase_folded_lc`
y-limits should include the binned data for low-S/N eclipses.

*Done when* every plot method runs and saves its figure (jstark once missed a
crash because a test never drew the figure, notes 5.21) on:
- a transit + GP fit;
- an eclipse + ramp fit;
- a phase curve;
- an RV fit with an RV GP and two planets;
- a joint transit + RV fit.

Also, the JAX plot arrays must match jstark's for the same draws
(`test_plots_of_jax_fit_match_juliet_with_the_same_draws` as the model).

**Phase 5: eclipse mapping.** `EclipseMap` and `EigenMap` through
`load(planet_map=...)`. Eigen reference and selection (`eigen_reference`,
`select_eigenmap`, `_setup_eigenmaps`, `fit.py:494-672`). Positivity (`'grid'`
soft wall, `'reject'` with the NSS and IS lnZ corrections, `fit.py:673-803`).
`planet_map()`, map rows in `summary`, `model_comparison`, `mapplots`. *Done
when* the ported `test_emap.py` tests pass (the spectroscopic ones move to
Phase 7 or go).

**Phase 6: further features** (decided D5, all in scope): TTVs (8.6), `extra_loglikelihood` (8.5),
non-linear functions on RVs (8.7). *Done when* each matches juliet's
log-likelihood at prior draws (where juliet has the feature) and a synthetic
TTV fit recovers injected per-transit shifts.

**Phase 7: optional many-fit batching and benchmark.** A generic
`osiris.fit_many(datasets, sampler='blackjax-nuts', batch=None, nproc=1)`
over `load` objects of the same structure (`batch.run_batch`, `structure`,
`stack_data`, padding with `mask`/`_PAD_VARIANCE`, window padding of maps,
per-fit seeds via `fold_in`). Plus `python -m osiris.benchmark`. Ask first:
the user said spectroscopic fits are not needed, but this is the generic
machinery behind them and it pays off on a GPU.

**Phase 8: docs and examples.** README. A user guide in the order of juliet's
tutorials: transit, RVs, joint, GPs, eclipses and phase curves, eclipse
maps, samplers and evidence, checkpoints, GPU. API pages. Small example
scripts with synthetic data. Continuous integration (CPU, quick tests only)
if the user wants it.

---

## 10. Tests

jstark tests to port: `jstark/tests/test_jaxfit.py` (40 tests) and
`jstark/tests/test_emap.py` (31). Many build a `BroadbandFit` from
`LightCurves`. Rewrite those to use `osiris.load` with arrays, keeping the
numbers and tolerances.

- **Reference tests** compare with juliet, batman, radvel, celerite, george,
  starry and dynesty. Put them behind `pytest.mark.reference` and skip them
  when the package is missing (`pytest.importorskip`). Extra `osiris-exo[test]`
  installs them. Tolerances are in the notes (5.10, 5.12, 5.13, 5.21):
  quadratic/linear transits < 0.1 ppm; other LD laws 2.8-7.9 ppm against
  juliet's batman but <= 0.15 ppm against batman with `max_err=0.01`; GP lnL
  1e-14 (exact kernels) or 2e-5 (Matern, because juliet uses celerite's eps
  approximation); RVs < 1e-8 m/s with a converged solver; maps 3.6e-10 ppm
  against the uniform-disk eclipse.
- **Model tests** (no reference package): gradients against finite
  differences, prior transforms against scipy, padding exactness, checkpoint
  same-draws, positivity masks, eigen-basis properties, map frame conventions.
- **Recovery tests** with short chains (e.g. `nwarmup=300, nsamples=300`),
  kept quick: the jstark JAX suite takes ~4 min and the map suite ~8 min.
  Mark slow tests and keep a quick default run.
- **Mapping of jstark tests:** `test_prior_transforms_and_densities`,
  `test_limb_darkening_laws_against_batman`, `test_eclipse_and_overlap`,
  `test_transit_*`, `test_eclipse_*`, `test_two_planets_*`,
  `test_non_linear_groups_and_shared_parameters`,
  `test_other_ld_parametrisations`, `test_unsupported_features_raise`
  (update the list: RV GPs and linear models are now supported; global
  `_lc`/`_rv` GPs, TTVs unless added, catwoman and kelp still raise),
  `test_gradient_and_density`, `test_sampler_names`,
  `test_jax_fit_recovers_and_reloads`, `test_jax_fit_options_and_errors`,
  `test_jax_fit_needs_jax_numpy_functions`, `test_gp_kernels_against_juliet`,
  `test_sho_rho_*`, `test_two_sho_fit_recovers_timescales`,
  `test_gp_fit_and_residuals`, `test_radial_velocities_against_juliet`,
  `test_radial_velocity_fit`, `test_keplerian_of_the_evaluators`,
  `test_light_travel_delay_against_juliet`,
  `test_nested_sampling_evidence_against_dynesty` (known to fail
  intermittently; see 12.4), `test_planet_models_at_any_times`,
  `test_plots_of_jax_fit_match_juliet_with_the_same_draws`, checkpoint tests,
  and every `test_emap.py` test except `test_spectroscopic_eigenmaps_per_bin`
  and `test_batched_map_bins_match_their_own_models` (Phase 7).
  `test_posteriors_text_r1r2` needs the new writer.
- **pytest note** from jstark's environment: `pytest -o addopts=""` when
  pytest-doctestplus is not installed.

---

## 11. Environment and dependencies

- Python >= 3.11. Versions tested in jstark (conda env `jaxoplanet`): jax
  0.12.1, jaxoplanet 0.2.0, blackjax 1.7.1, numpyro 0.22.0, tinygp 0.3.1; use
  them as lower bounds.
- Required: numpy, scipy, astropy (tables, `.ecsv`), matplotlib, jax,
  jaxoplanet, blackjax, numpyro, tinygp. Optional: `corner` (plots),
  `blackjax[progress]` (progress bars; without it one line per stage is
  printed). Extra `test`: pytest, juliet, batman-package, radvel, celerite,
  george, dynesty, starry (if needed), setuptools (batman imports distutils
  on Python >= 3.12).
- GPU: `pip install "jax[cuda12]"`. The V100 needs CUDA 12 (CUDA 13 dropped
  Volta).
- Develop in a new conda env named `osiris` (decided D11); do not install into
  jstark's `jaxoplanet` env.

---

## 12. Lessons from jstark (do not regress)

1. **Float64 everywhere.** Import the package before tracing anything; full
   BJDs and ppm signals need x64.
2. **Whitening is essential.** NUTS samples in `u = L^-1 (z - z_map)` with `L`
   from the Laplace covariance at the L-BFGS maximum (Hessian eigenvalues made
   positive and floored). Without it, Stan-style mass-matrix regularisation
   assumes unit-scale parameters and runs hit the maximum tree depth (> 10 min
   instead of 28 s; notes 5.11). Defaults: dense mass, `target_accept` 0.9
   (0.8 gave divergences).
3. **NaN Hessians.** starry's occultation has NaN second derivatives inside
   total occultation; `laplace_covariance` then fell back to the identity
   silently. Fixed in `emap.planet_flux`, and `laplace_covariance` now warns.
   Keep both, and the test `test_hessian_finite_through_the_eclipse`.
4. **blackjax-nss evidence.** It is biased with wide, prior-dominated jitter
   priors and too few slice steps: -0.9 nats with `sigma_w` LU(0.1, 1e5) at
   5 x dim steps, fine at 100 x dim. Its quoted errors understate the
   run-to-run scatter by 1.6-1.9x when `sigma_w` is free. In 40-D needle toys
   every nested sampler missed the needle while NUTS + importance sampling was
   exact; NUTS + IS fails on bananas (flagged by Pareto k) and silently misses
   minor modes. Report Pareto k with IS lnZ, and tell users to compare the
   two estimates (notes 5.18). The default jitter
   prior LU(0.1, 1e4) ppm matters here.
5. **NUTS cannot hop between separated modes** (eclipse-time modes in GJ 3929
   b, inverted-eclipse mode). Document it. Recommend fixing or narrowing times
   from independent constraints, or comparing fits by evidence.
6. **Long ramp timescales** are degenerate with linear trends and phase
   curves. Advise capping `ramptau` (e.g. LU(2 cadences, 0.1 d)) when it runs
   to the top of its prior.
7. **Package findings behind reference-test tolerances:**
   - radvel 1.5.0's NumPy Kepler solver stops after one iteration. Give radvel
     a converged solver in tests.
   - juliet's george GPs use the approximate HODLR solver; osiris solves
     exactly.
   - juliet's Matern is celerite's eps = 0.01 approximation; osiris uses the
     exact Matern-3/2 (differences up to 1.2 in lnL over a 27-day span).
   - juliet's `exp` kernel takes a variance (`GP_sigma`) and a rate
     (`GP_timescale`, 1/day), not an amplitude and a timescale.
   - george's multi-dimensional constant kernel is n x the amplitude
     (reproduced).
   - batman's exponential law is off by up to 30 ppm near the limb.
   - batman fixes its integration step for non-polynomial laws at juliet's
     initial parameters.
8. **Two-SHO kernel:** sample unordered and relabel draws so that `rho1 < rho2`
   (`gp.relabel`). A hard ordering wall gave 1710 divergences.
9. **Maps:**
   - Pixel priors are the user's; there is no default (decided 2026-12-13).
   - Log-normal priors work; log-uniform on 16 pixels cannot be sampled.
   - Softplus transform for pixel parameters.
   - `positive='reject'` (default for `EigenMap`) drops negative-map draws
     after sampling and corrects NSS and IS lnZ by the prior positive
     fraction, drawn adaptively in chunks. The soft grid wall breaks NUTS for
     eigenmaps.
   - Build positivity grids under `jax.ensure_compile_time_eval()` (a tracer
     bug, notes 5.23).
   - Latitudes from eigenmaps with N = 4 are fixed by the basis.
10. **Batched padding:** padded points get zero residual and variance 1e20 in
    GPs, and their constant terms are removed. Map windows are padded only to
    the longest window. A fit's random keys come from its index (`fold_in`).
11. **CPU threads:** XLA's CPU pool cannot be limited in jax 0.12. One JAX
    process keeps ~2.7 cores busy. Each JAX worker needs ~1-1.5 GB.
12. **User functions** must use `jax.numpy` on parameters. jstark raises a
    `TypeError` that says so; keep that test.
13. **Checkpoints:** written atomically (`.tmp` + rename), with sampler,
    options and library versions. Only `progress`, `checkpoint_every` and
    (NSS) `max_steps` may change on resume. The warmup is one compiled call
    and is not split. A resumed run gives bit-identical draws on the same
    device.

---

## 13. Decisions for the user (ask before the phase that needs them)

| # | Question | Recommendation or decision |
| --- | --- | --- |
| D0 | Package name | **Decided:** import name `osiris`, PyPI name `osiris-exo` (section 1) |
| D1 | License | **Decided 2026-12-15:** GPL-3.0-or-later |
| D2 | Missing nuisance priors | **Decided 2026-12-15:** the fit stops with an error listing all missing priors, as juliet does (nothing added silently) |
| D3 | Normalise fluxes / standardise linear regressors by default? | **Decided 2026-12-15:** no and no (an opt-in `standardise_lm` may stay) |
| -- | Global GP models | **Decided 2026-12-15:** out of scope; shared hyperparameters across instruments are in scope (8.2) |
| D4 | File names in `out_folder` | **Decided:** plain names without a prefix, text files as `.txt` (`lc.txt`, `priors.txt`, `posteriors.txt`, ...), draws in `posteriors.npz` (section 7 item 7) |
| D5 | Optional features | **Decided:** all three in scope: TTVs, `extra_loglikelihood`, RV non-linear functions (Phase 6) |
| D6 | Default `ta` for RV trends | **Decided:** middle of the RV times, stored in the record |
| D7 | juliet-only fit options | **Decided:** `TypeError` |
| D8 | `fp` missing for an eclipse instrument | **Decided:** error (with the other missing priors) |
| D9 | Exponential ramps | **Decided:** keep them, switched on by their priors, any number of terms (section 3.5); no `ramps=` keyword |
| D10 | Phase 7 (`fit_many`, benchmark) | **Decided:** optional; ask again after Phase 5 |
| D11 | Environment | **Decided:** a new conda env named after the package |
| D12 | Repository | **Decided:** the user creates the GitHub repository once the name is chosen, and the local folder, probably under `/Users/jaspa/Documents/Codes/`. Do not create remotes yourself |
| D13 | `plot_fake_allan_deviation` for RV instruments | **Decided 2026-12-15:** light curves only; an RV instrument raises a clear `ValueError` (sparse RV sampling makes the curve uninformative) |

---

## 14. Example (target for Phase 1-3)

```python
import numpy as np
import osiris

priors = {
    'P_p1': ('normal', [4.0552842, 1e-5]), 't0_p1': ('normal', [2459791.612, 1e-3]),
    'a_p1': ('uniform', [5, 20]), 'b_p1': ('uniform', [0, 1]),
    'p_p1_TESS': ('uniform', [0, 0.3]), 'p_p1_NRS1': ('uniform', [0, 0.3]),
    'q1_TESS': ('uniform', [0, 1]), 'q2_TESS': ('uniform', [0, 1]),
    'q1_NRS1': ('uniform', [0, 1]), 'q2_NRS1': ('uniform', [0, 1]),
    'ecc_p1': ('fixed', 0.), 'omega_p1': ('fixed', 90.), 'K_p1': ('uniform', [0, 100]),
    'mdilution_TESS': ('fixed', 1.), 'mdilution_NRS1': ('fixed', 1.),
    'mflux_TESS': ('normal', [0, 0.1]), 'mflux_NRS1': ('normal', [0, 0.1]),
    'sigma_w_TESS': ('loguniform', [0.1, 1e4]), 'sigma_w_NRS1': ('loguniform', [0.1, 1e4]),
    'theta0_NRS1': ('uniform', [-1, 1]),
    'GP_sigma_TESS': ('loguniform', [1e-6, 1e-2]), 'GP_rho_TESS': ('loguniform', [1e-3, 10]),
    'mu_HARPS': ('uniform', [-100, 100]), 'sigma_w_HARPS': ('loguniform', [0.01, 100]),
    'GP_sigma_HARPS': ('loguniform', [0.1, 100]), 'GP_rho_HARPS': ('loguniform', [1, 100]),
}
dataset = osiris.load(priors=priors,
                       t_lc={'TESS': tt, 'NRS1': tj}, y_lc={'TESS': ft, 'NRS1': fj},
                       yerr_lc={'TESS': et, 'NRS1': ej},
                       linear_regressors_lc={'NRS1': dy[:, None]},
                       GP_regressors_lc={'TESS': tt},
                       t_rv={'HARPS': trv}, y_rv={'HARPS': rv}, yerr_rv={'HARPS': erv},
                       GP_regressors_rv={'HARPS': trv},
                       ld_laws='quadratic', out_folder='joint')
results = dataset.fit(sampler='blackjax-nuts', nchains=4, nwarmup=1000, nsamples=1000)
print(results.summary())
m, lo, hi = results.lc.evaluate('NRS1', return_err=True)
results.plots().phase_folded_lc(instruments=['NRS1'])
# evidence: a second dataset object with its own out_folder, then NSS
nss = osiris.load(priors=priors, input_folder='joint', out_folder='joint_nss').fit(
    sampler='blackjax-nss', nlive=1000)
print(nss.posteriors['lnZ'], nss.posteriors['lnZerr'])
```
