# Parameter names

Every parameter osiris knows, by the name its prior takes. The names follow juliet:
`p1`, `p2`, ... are planets; `TESS`, `HARPS`, ... stand for your instrument names.

**Suffixes.** A planet parameter without an instrument (`p_p1`) applies to every
instrument; with one (`p_p1_TESS`) to that instrument; with several (`p_p1_TESS_GB`) it
is shared by them. Instrument parameters work the same way (`q1_TESS_GB`,
`sigma_w_HARPS_ESPRESSO`), and a group name stands for its instruments
({doc}`data_and_priors`).

## Orbits

| name | meaning | units |
| --- | --- | --- |
| `P_p1` | period | days |
| `t0_p1` | time of transit centre (conjunction) | BJD |
| `a_p1` | semi-major axis over stellar radius, a/R* | |
| `rho` | stellar density, instead of every `a_p<n>` | kg/m³ |
| `b_p1` | impact parameter | |
| `ecc_p1`, `omega_p1` | eccentricity, argument of periastron | –, degrees |
| `ecosomega_p1`, `esinomega_p1` | e cos ω, e sin ω (instead of `ecc`, `omega`) | |
| `secosomega_p1`, `sesinomega_p1` | √e cos ω, √e sin ω (instead of `ecc`, `omega`) | |

## Transits

| name | meaning | units |
| --- | --- | --- |
| `p_p1` | radius ratio Rp/R* | |
| `r1_p1`, `r2_p1` | instead of `b_p1`, `p_p1`: Espinoza (2018), with the `fit` options `pl`, `pu` | |
| `p1_p1`, `p2_p1` | instead of `p_p1`: radii of the two semicircles of an asymmetric (catwoman) planet; `p2` takes the instrument suffix of `p1` | |
| `phi_p1` | angle of the line between the semicircles (90: `p1` trailing/evening, `p2` leading/morning limb), in [-90, 90] | degrees |
| `q1_TESS`, `q2_TESS` | limb darkening, Kipping (2013) (quadratic, square-root, logarithmic laws; `q1` alone: linear) | |
| `u1_TESS`, `u2_TESS` | limb-darkening coefficients (every two-coefficient law; `u1` alone: linear) | |
| `c1_TESS` ... `c4_TESS` | coefficients of the non-linear law | |

## Light-curve instruments

| name | meaning | units |
| --- | --- | --- |
| `mdilution_TESS` | dilution factor (1: none) | |
| `mflux_TESS` | flux offset | relative flux |
| `sigma_w_TESS` | jitter, added in quadrature to the errors | ppm |
| `theta0_TESS`, `theta1_TESS`, ... | coefficients of the linear regressors | relative flux per regressor unit |
| `rampamp_TESS`, `ramptau_TESS` | exponential ramp `1 + A exp(-(t - t_first)/tau)` | –, days |
| `rampamp1_TESS`, `ramptau1_TESS`, `rampamp2_TESS`, ... | several ramp terms | |

## Eclipses and phase curves

| name | meaning | units |
| --- | --- | --- |
| `fp_p1`, `fp_p1_MIRI` | eclipse depth (planet-to-star flux at the eclipse) | relative flux |
| `t_secondary_p1` | time of mid-eclipse (or `light_travel_delay=True`) | BJD |
| `phaseoffset_p1_MIRI` | juliet's sinusoidal phase curve: offset of the maximum | degrees |
| `C1_p1_MIRI`, `D1_p1_MIRI`, `C2_p1_MIRI`, `D2_p1_MIRI` | Cowan & Agol (2008) phase curve (missing `C2`, `D2`: 0) | relative flux |
| `aglambert_p1` | Lambertian sphere: geometric albedo | |
| `singlescat_p1`, `g_p1` | kelp homogeneous reflection: single-scattering albedo, asymmetry | |
| `agkelp_p1`, `w0_p1`, `wp_p1`, `x1_p1`, `x2_p1` (or `x1prime_p1`, `x2prime_p1`) | kelp inhomogeneous reflection: geometric albedo, single-scattering albedos, band longitudes | –, –, –, degrees |
| `gkelp_p1` (instead of `agkelp_p1`) | kelp inhomogeneous reflection: asymmetry factor `g` in (-1, 1); the geometric albedo follows from it | – |
| `wa_p1`, `wb_p1` (instead of `w0_p1`, `wp_p1`); `y1_p1`, `y2_p1` (instead of `x1_p1`, `x2_p1`) | kelp inhomogeneous reflection, Kipping-style: each in [0, 1]; uniform priors are uniform over `w0 + wp <= 1` and over `sin x1 <= sin x2` | – |
| `cml11_p1`, `hotspotoff_p1`, `wdrag_p1`, `alpha_p1`, `fprime_p1` | kelp thermal emission: C₁₁, hot-spot offset, drag frequency, α, greenhouse factor f′ | –, degrees, –, –, – |
| `abond_p1`, `epsilon_p1`, `fgreen_p1` | Hu et al. (2015): Bond albedo, radiative/advective time ratio (> 0: eastward), greenhouse factor | |
| `tcond_p1`, `kappa_p1` | Hu et al. (2015) clouds: condensation temperature, cloud reflectivity ratio r₁/r₀ | K, – |
| `tcfrac_p1` (instead of `tcond_p1`) | Hu et al. (2015) clouds: `tcond` as a fraction of the dayside temperature range, in [0, 1] | – |
| `ra_p1`, `rb_p1` (instead of `abond_p1`, `kappa_p1`; with `tcfrac_p1`) | Hu et al. (2015): Kipping-style reflectivities in [0, 1], `r0 + r1 = sqrt(ra)`, `r0 = sqrt(ra) rb`; the Bond albedo follows | –, – |
| `refl0_p1`, `refl1_p1`, `xi1_p1`, `xi2_p1` | Hu et al. reflection alone: reflectivities, band longitudes | –, –, degrees, degrees |
| `teff` | stellar effective temperature, for the thermal models | K |

Phase-curve parameters may carry an instrument suffix like the eclipse depth
(`aglambert_p1_CHEOPS`). See {doc}`05_eclipses_phase_curves` for the models and their
sign conventions.

## Eclipse maps

| name | meaning |
| --- | --- |
| `pix_p1` | prior of every pixel of an `EclipseMap` (planet flux per pixel, stellar units) |
| `pix0_p1`, `pix1_p1`, ... | the prior of one pixel |
| `fmap_p1` | `EigenMap`: planet flux of the uniform map |
| `eig_p1` | `EigenMap`: prior of every eigenmap weight |
| `eig1_p1`, `eig2_p1`, ... | the prior of one weight |

## Transit-timing variations

| name | meaning | units |
| --- | --- | --- |
| `dt_p1_TESS_3` | shift of transit 3 (counted from `t0_p1`) in `TESS` | days |
| `T_p1_TESS_3` | time of transit 3 in `TESS` (then `P_p1`, `t0_p1` are derived, without priors) | BJD |

## Radial velocities

| name | meaning | units |
| --- | --- | --- |
| `K_p1` | semi-amplitude | RV units |
| `mu_HARPS` | offset | RV units |
| `sigma_w_HARPS` | jitter | RV units |
| `rv_intercept`, `rv_slope`, `rv_quad` | trend `rv_intercept + rv_slope (t - ta) + rv_quad (t - ta)²` | RV units, per day, per day² |
| `theta0_HARPS`, ... | coefficients of the linear regressors | RV units per regressor unit |

## Gaussian processes

`GP_<hyperparameter>_<instrument>`; the set of names chooses the kernel
({doc}`04_gps`):

| hyperparameters | kernel |
| --- | --- |
| `sigma`, `rho` | Matern-3/2 (celerite) |
| `sigma`, `timescale` | exponential (celerite) |
| `sigma`, `timescale`, `rho` | exponential × Matern (celerite) |
| `S0`, `Q`, `omega0` | simple harmonic oscillator (celerite) |
| `S0`, `Q`, `rho` | SHO with ω₀ = 2π/ρ (osiris only) |
| `S01`, `Q1`, `rho1`, `S02`, `Q2`, `rho2` | two SHOs (osiris only) |
| `B`, `C`, `L`, `Prot` | quasi-periodic (celerite) |
| `sigma`, `Q0`, `period`, `f`, `dQ` | double SHO / rotation (celerite) |
| `sigma`, `rho`, `S0`, `Q`, `omega0` | Matern + SHO |
| `sigma`, `alpha0`, `alpha1`, ... | squared exponential (george, multi-dimensional) |
| `sigma`, `malpha0`, `malpha1`, ... | Matern-3/2 (george, multi-dimensional) |
| `sigma`, `alpha`, `Gamma`, `Prot` | quasi-periodic (george) |

## Functions of your own

The parameters of your non-linear functions and extra log-likelihood terms may have any
names that are not taken by the tables above; they need priors like any other
({doc}`10_ttvs_and_functions`).

## Reserved words

Instrument names cannot be any of the words used in parameter names: `p`, `P`, `t0`,
`a`, `b`, `rho`, `inc`, `ecc`, `e`, `omega`, `w`, `sigma`, `q1`–`q4`, `u1`, `u2`,
`c1`–`c4`, `fp`, `C1`, `C2`, `D1`, `D2`, `L`, `mflux`, `mdilution`, `GP`, `lc`, `rv`,
`phaseoffset`, `dt`, `T`, `secosomega`, `sesinomega`, `esinomega`, `ecosomega`, `r1`,
`r2`, `K`, `mu`, `phi`, and the names of the phase-curve parameters.
